"""Ingestion, normalization, validation, canonical hashing and history merge.

Rules (see DECISIONS.md):
* a row is valid only if date is a real ISO date, all prices finite & positive,
  low <= min(open, close) <= max(open, close) <= high, volume a non-negative integer;
* duplicate dates in one snapshot: identical copies collapse to one, conflicting copies are
  rejected (we never guess which one is right);
* the latest snapshot is authoritative for the date range it covers; history older than the
  snapshot is kept from earlier valid observations;
* nothing is ever imputed or fabricated.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path

import pandas as pd

REQUIRED = ("date", "open", "high", "low", "close", "volume")
PRICE_COLS = ("open", "high", "low", "close")


# ------------------------------------------------------------------ canonical hashing
def canonical_json(bars: list) -> str:
    """Reference canonicalisation from the contract (stable sort by date)."""
    ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def canonical_sha256(bars: list) -> str | None:
    try:
        return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()
    except (ValueError, TypeError):
        return None  # e.g. NaN present -> only allowed for INVALID_DATA abstentions


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ row validation
def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_bar(raw) -> tuple[dict | None, list[str]]:
    """Return (normalized bar, errors). Normalized bar is None when invalid."""
    errs: list[str] = []
    if not isinstance(raw, dict):
        return None, ["row is not an object"]
    for k in REQUIRED:
        if k not in raw or raw[k] is None:
            errs.append(f"missing/null {k}")
    if errs:
        return None, errs
    d = raw["date"]
    try:
        if not isinstance(d, str) or len(d) != 10:
            raise ValueError
        _date.fromisoformat(d)
    except ValueError:
        errs.append(f"invalid date {d!r}")
    for k in PRICE_COLS:
        if not _is_num(raw[k]):
            errs.append(f"non-finite {k}")
        elif float(raw[k]) <= 0:
            errs.append(f"non-positive {k}")
    v = raw["volume"]
    if not _is_num(v):
        errs.append("non-numeric volume")
    else:
        if float(v) < 0:
            errs.append("negative volume")
        if float(v) != int(float(v)):
            errs.append("fractional volume")
    if errs:
        return None, errs
    o, h, l, c = (float(raw[k]) for k in PRICE_COLS)
    if h < l:
        errs.append("high < low")
    if not (l <= o <= h):
        errs.append("open outside [low, high]")
    if not (l <= c <= h):
        errs.append("close outside [low, high]")
    if errs:
        return None, errs
    return {"date": d, "open": o, "high": h, "low": l, "close": c, "volume": int(float(v))}, []


@dataclass
class SnapshotValidation:
    valid: dict = field(default_factory=dict)          # date -> normalized bar
    invalid_dates: set = field(default_factory=set)   # dates present but rejected
    issues: list = field(default_factory=list)        # human-readable issues
    n_rows: int = 0
    n_invalid_rows: int = 0
    first_date: str | None = None
    last_date: str | None = None
    out_of_order: bool = False

    @property
    def ok(self) -> bool:
        return self.n_invalid_rows == 0 and not self.out_of_order


def validate_snapshot(bars: list) -> SnapshotValidation:
    res = SnapshotValidation(n_rows=len(bars) if isinstance(bars, list) else 0)
    if not isinstance(bars, list):
        res.issues.append("bars is not a list")
        return res
    seen: dict[str, dict] = {}
    dates_in_order = []
    for i, raw in enumerate(bars):
        bar, errs = validate_bar(raw)
        rd = raw.get("date") if isinstance(raw, dict) else None
        if isinstance(rd, str):
            dates_in_order.append(rd)
        if errs:
            res.n_invalid_rows += 1
            res.issues.append({"row": i, "date": rd, "errors": errs})
            if isinstance(rd, str):
                res.invalid_dates.add(rd)
            continue
        if bar["date"] in seen:
            if seen[bar["date"]] != bar:
                res.n_invalid_rows += 1
                res.issues.append({"row": i, "date": bar["date"], "errors": ["conflicting duplicate date"]})
                res.invalid_dates.add(bar["date"])
            else:
                res.issues.append({"row": i, "date": bar["date"], "errors": ["identical duplicate collapsed"]})
                res.n_invalid_rows += 1
            continue
        seen[bar["date"]] = bar
    if dates_in_order != sorted(dates_in_order):
        res.out_of_order = True
        res.issues.append("rows not in ascending date order")
    res.valid = {d: b for d, b in seen.items() if d not in res.invalid_dates}
    all_dates = sorted(set(dates_in_order))
    if all_dates:
        res.first_date, res.last_date = all_dates[0], all_dates[-1]
    return res


# ------------------------------------------------------------------ CSV ingestion
def load_csv(path: str | Path) -> tuple[pd.DataFrame, SnapshotValidation, list[dict]]:
    """Load the development CSV; returns (clean frame, validation report, raw records)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "name" in df.columns:  # tolerate multi-ticker source files
        df = df[df["name"].astype(str).str.upper() == "NVDA"]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"dataset missing columns {missing}")
    records = []
    for r in df[list(REQUIRED)].to_dict("records"):
        rec = {}
        for k, v in r.items():
            if k == "date":
                rec[k] = None if pd.isna(v) else str(v)[:10]
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                rec[k] = None
            elif k == "volume" and float(v) == int(float(v)):
                rec[k] = int(float(v))
            else:
                rec[k] = float(v)
        records.append(rec)
    rep = validate_snapshot(records)
    return bars_to_frame(rep.valid.values()), rep, records


def bars_to_frame(bars) -> pd.DataFrame:
    df = pd.DataFrame(list(bars), columns=list(REQUIRED))
    if df.empty:
        return df
    return df.sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------ persistent history
class HistoryStore:
    """Valid bars by date. Latest snapshot is authoritative for its covered range."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.bars: dict[str, dict] = {}
        self._lock = threading.Lock()
        if path and path.exists():
            self.bars = json.loads(path.read_text())

    def seed(self, frame: pd.DataFrame):
        with self._lock:
            for b in frame.to_dict("records"):
                self.bars.setdefault(b["date"], b)
        self.save()

    def merge(self, rep: SnapshotValidation):
        if rep.first_date is None:
            return
        with self._lock:
            for d in [d for d in self.bars if rep.first_date <= d <= rep.last_date]:
                if d not in rep.valid:
                    del self.bars[d]  # covered by snapshot but not valid there -> drop
            self.bars.update(rep.valid)
        self.save()

    def frame(self, through: str | None = None) -> pd.DataFrame:
        with self._lock:
            bars = [b for d, b in self.bars.items() if through is None or d <= through]
        return bars_to_frame(bars)

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with self._lock:
                tmp.write_text(json.dumps(self.bars))
            tmp.replace(self.path)
