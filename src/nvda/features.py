"""Past-only features and next-session label.

Every feature for row t uses only bars dated <= t (rolling windows end at t, shifts are positive).
The label for row t uses the NEXT valid row's close, and is NaN for the final row, so the final
visible row can never be used for fitting. `tests/test_leakage.py` checks both properties.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "r1", "r1_l1", "r1_l2", "r1_l3", "r1_l4",
    "ret5", "ret10", "ret20",
    "vol10", "vol20", "vol_ratio",
    "hl_range", "oc", "vol_z",
    "ma20_gap", "up_frac20", "up_frac60",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: valid bars sorted by date. Returns frame with date, close, FEATURES, label."""
    out = pd.DataFrame({"date": df["date"].values, "close": df["close"].astype(float).values})
    c = out["close"]
    lr = np.log(c / c.shift(1))
    out["r1"] = lr
    for k in range(1, 5):
        out[f"r1_l{k}"] = lr.shift(k)
    for w in (5, 10, 20):
        out[f"ret{w}"] = np.log(c / c.shift(w))
    out["vol10"] = lr.rolling(10).std()
    out["vol20"] = lr.rolling(20).std()
    out["vol_ratio"] = out["vol10"] / out["vol20"]
    out["hl_range"] = np.log(df["high"].astype(float).values / df["low"].astype(float).values)
    out["oc"] = np.log(c.values / df["open"].astype(float).values)
    lv = np.log1p(df["volume"].astype(float).values)
    lv = pd.Series(lv)
    out["vol_z"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0, np.nan)
    out["ma20_gap"] = c / c.rolling(20).mean() - 1.0
    up = (lr > 0).astype(float).where(lr.notna())
    out["up_frac20"] = up.rolling(20).mean()
    out["up_frac60"] = up.rolling(60, min_periods=20).mean()
    nxt = c.shift(-1)
    out["label"] = np.where(nxt.isna(), np.nan, (nxt > c).astype(float))  # ties -> DOWN (0)
    out["label_date"] = out["date"].shift(-1)  # date whose close reveals the label
    return out.replace([np.inf, -np.inf], np.nan)


def labelled(feat: pd.DataFrame) -> pd.DataFrame:
    return feat.dropna(subset=FEATURES + ["label"]).reset_index(drop=True)


def latest_row(feat: pd.DataFrame) -> pd.DataFrame:
    last = feat.iloc[[-1]]
    return last if not last[FEATURES].isna().any(axis=None) else last.iloc[0:0]


def baseline_prob(labels: np.ndarray, window: int = 60) -> float:
    """Instructor baseline: historical UP fraction of up to `window` labels, clipped."""
    y = np.asarray(labels, dtype=float)[-window:]
    if len(y) == 0:
        return 0.5
    return float(np.clip(y.mean(), 0.05, 0.95))
