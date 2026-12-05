import json
import math

from nvda.data import HistoryStore, canonical_sha256, load_csv, validate_bar, validate_snapshot

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


def test_good_bar_valid():
    bar, errs = validate_bar(GOOD)
    assert errs == [] and bar["close"] == 123.0


def test_malformed_rows_rejected():
    cases = [
        {**GOOD, "close": None},                 # null close
        {**GOOD, "volume": -5},                  # negative volume
        {**GOOD, "volume": 10.5},                # fractional volume
        {**GOOD, "high": 118.0},                 # high < low / open
        {**GOOD, "close": 130.0},                # close above high
        {**GOOD, "open": 0.0, "low": 0.0},       # non-positive price
        {**GOOD, "date": "2025-02-30"},          # impossible date
        {**GOOD, "close": float("nan")},         # NaN
        {**GOOD, "open": True},                  # bool is not a number
    ]
    for c in cases:
        bar, errs = validate_bar(c)
        assert bar is None and errs, c


def test_zero_volume_allowed():
    assert validate_bar({**GOOD, "volume": 0})[1] == []


def test_duplicates_identical_collapse_conflicting_rejected():
    b2 = {**GOOD, "date": "2025-03-07"}
    rep = validate_snapshot([GOOD, GOOD, b2])
    assert "2025-03-06" in rep.valid and rep.n_invalid_rows == 1
    rep = validate_snapshot([GOOD, {**GOOD, "close": 121.0}, b2])
    assert "2025-03-06" not in rep.valid and "2025-03-06" in rep.invalid_dates
    assert "2025-03-07" in rep.valid


def test_out_of_order_flagged():
    rep = validate_snapshot([{**GOOD, "date": "2025-03-07"}, GOOD])
    assert rep.out_of_order and not rep.ok


def test_canonical_hash_matches_reference():
    bars = [{**GOOD, "date": "2025-03-07"}, GOOD]
    ref = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    import hashlib
    assert canonical_sha256(bars) == hashlib.sha256(ref.encode()).hexdigest()
    assert canonical_sha256([{**GOOD, "close": math.nan}]) is None


def test_load_csv(csv_path):
    df, rep, _ = load_csv(csv_path)
    assert rep.ok and len(df) == 400 and list(df.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_history_snapshot_authoritative_and_repair(tmp_path):
    h = HistoryStore(tmp_path / "h.json")
    a, b, c = GOOD, {**GOOD, "date": "2025-03-07"}, {**GOOD, "date": "2025-03-10"}
    h.merge(validate_snapshot([a, b]))
    h.merge(validate_snapshot([b, {**c, "close": None}]))   # malformed latest -> not stored
    assert "2025-03-10" not in h.bars and "2025-03-06" in h.bars  # older history kept
    h.merge(validate_snapshot([b, c]))                     # repaired on next release
    assert "2025-03-10" in h.bars
    assert HistoryStore(tmp_path / "h.json").bars.keys() == h.bars.keys()  # persisted
