"""File-based model registry with an atomic serving pointer, promotion history and rollback."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .data import file_sha256


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Registry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.current_file = self.root / "current.json"
        self.history_file = self.root / "promotions.jsonl"
        self._lock = threading.RLock()
        self.model = None
        self.meta: dict | None = None

    # ---------------------------------------------------------------- versions
    def versions(self) -> list[str]:
        vs = [p.name for p in self.root.glob("nvda-v*") if p.is_dir()]
        return sorted(vs, key=lambda v: int(v.split("-v")[1]))

    def next_version(self) -> str:
        vs = self.versions()
        return f"nvda-v{int(vs[-1].split('-v')[1]) + 1 if vs else 1}"

    def save_candidate(self, result, extra_meta: dict) -> dict:
        """Persist a candidate artifact (not yet serving). Returns its metadata."""
        with self._lock:
            version = self.next_version()
            d = self.root / version
            d.mkdir(parents=True)
            path = d / "model.joblib"
            joblib.dump({"model": result.model, "family": result.family}, path)
            meta = {
                "model_version": version,
                "model_path": str(path),
                "model_sha256": file_sha256(path),
                "family": result.family,
                "params": result.params,
                "trained_through": result.trained_through,
                "first_date": result.first_date,
                "n_train": result.n_train,
                "holdout_metrics": result.metrics,
                "baseline_metrics": result.baseline_metrics,
                "selection": result.selection,
                "reference": result.reference,
                "created_at": utcnow(),
                **extra_meta,
            }
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            return meta

    def read_meta(self, version: str) -> dict:
        return json.loads((self.root / version / "meta.json").read_text())

    # ---------------------------------------------------------------- serving
    def promote(self, version: str, reason: str, gate: dict | None = None) -> dict:
        with self._lock:
            old = self.meta
            meta = self.read_meta(version)
            model = self._load_verified(meta)
            tmp = self.current_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"model_version": version, "model_sha256": meta["model_sha256"],
                                       "promoted_at": utcnow()}))
            os.replace(tmp, self.current_file)
            self.model, self.meta = model, meta
            rec = {"timestamp_utc": utcnow(), "action": "PROMOTE", "new_version": version,
                   "new_sha256": meta["model_sha256"],
                   "old_version": old["model_version"] if old else None,
                   "old_sha256": old["model_sha256"] if old else None,
                   "reason": reason, "gate": gate}
            with open(self.history_file, "a") as f:
                f.write(json.dumps(rec) + "\n")
            return rec

    def record_rejection(self, version: str, reason: str, gate: dict | None):
        with open(self.history_file, "a") as f:
            f.write(json.dumps({"timestamp_utc": utcnow(), "action": "REJECT", "candidate_version": version,
                                "serving_version": self.meta["model_version"] if self.meta else None,
                                "reason": reason, "gate": gate}) + "\n")

    def _load_verified(self, meta: dict):
        path = Path(meta["model_path"])
        if not path.exists():  # allow relocated volume
            path = self.root / meta["model_version"] / "model.joblib"
        if file_sha256(path) != meta["model_sha256"]:
            raise RuntimeError(f"hash mismatch for {meta['model_version']}")
        return joblib.load(path)["model"]

    def load_current(self) -> bool:
        """Load the serving model; on failure fall back to the previous promoted version."""
        with self._lock:
            if not self.current_file.exists():
                return False
            cur = json.loads(self.current_file.read_text())["model_version"]
            promoted = []
            if self.history_file.exists():
                for line in self.history_file.read_text().splitlines():
                    r = json.loads(line)
                    if r.get("action") == "PROMOTE":
                        promoted.append(r["new_version"])
            order = [cur] + [v for v in reversed(promoted) if v != cur]
            for v in order:
                try:
                    meta = self.read_meta(v)
                    self.model, self.meta = self._load_verified(meta), meta
                    if v != cur:  # rollback path
                        self.promote(v, reason=f"fallback: serving {cur} failed to load")
                    return True
                except Exception:  # noqa: BLE001 - try next known-good version
                    continue
            self.model, self.meta = None, None
            return False

    @property
    def version(self) -> str | None:
        return self.meta["model_version"] if self.meta else None
