"""Drift / bias detection.

Data drift: two-sample Kolmogorov-Smirnov on recent daily log-returns and log-volume versus the
serving model's reference window (last 250 training sessions), plus a volatility ratio.
A KS component fires only if D exceeds BOTH the alpha=0.01 critical value and a practical floor.
Performance drift ("bias"): rolling Brier and |mean(p) - mean(y)| on matured predictions only.
Malformed rows are excluded before this runs: data-quality failures are not drift evidence.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import POLICY, Policy


def ks_statistic(a, b) -> float:
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return 0.0
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / len(a)
    cdf_b = np.searchsorted(b, allv, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_critical(n: int, m: int, c: float) -> float:
    return c * math.sqrt((n + m) / (n * m))


def check_drift(recent_bars: pd.DataFrame, reference: dict, matured: list[dict],
                policy: Policy = POLICY) -> dict:
    out = {"window": policy.drift_window, "components": {}, "data_drift": False, "perf_drift": False}
    rb = recent_bars.tail(policy.drift_window + 1)
    rets = np.log(rb["close"].astype(float) / rb["close"].astype(float).shift(1)).dropna().values
    lvol = np.log1p(rb["volume"].astype(float).values[1:]) if len(rb) > 1 else np.array([])
    ref_r = np.asarray(reference.get("returns", []), float)
    ref_v = np.asarray(reference.get("log_volume", []), float)
    stat_max, thr_used = 0.0, None
    if len(rets) >= policy.drift_min_window and len(ref_r) >= 50:
        for name, cur, ref in (("returns_ks", rets, ref_r), ("log_volume_ks", lvol, ref_v)):
            d = ks_statistic(cur, ref)
            thr = max(ks_critical(len(cur), len(ref), policy.ks_alpha_coeff), policy.ks_min_stat)
            out["components"][name] = {"statistic": round(d, 4), "threshold": round(thr, 4),
                                       "n_recent": int(len(cur)), "n_ref": int(len(ref)),
                                       "detected": bool(d > thr)}
            if d / thr > (stat_max / thr_used if thr_used else 0):
                stat_max, thr_used = d, thr
        ratio = float(np.std(rets, ddof=1) / max(np.std(ref_r, ddof=1), 1e-12))
        out["components"]["vol_ratio"] = {"statistic": round(ratio, 4),
                                          "threshold": [policy.vol_ratio_low, policy.vol_ratio_high],
                                          "detected": bool(ratio > policy.vol_ratio_high or ratio < policy.vol_ratio_low)}
        out["data_drift"] = any(c["detected"] for c in out["components"].values())
        out["sufficient"] = True
    else:
        out["sufficient"] = False
        out["reason"] = f"need >= {policy.drift_min_window} recent returns"
    mat = [m for m in matured if m.get("outcome") is not None and m.get("probability_up") is not None]
    mat = mat[-policy.perf_window:]
    if len(mat) >= policy.perf_min_labels:
        p = np.array([m["probability_up"] for m in mat], float)
        y = np.array([m["outcome"] for m in mat], float)
        b = float(np.mean((p - y) ** 2))
        bias = float(abs(p.mean() - y.mean()))
        out["components"]["rolling_brier"] = {"statistic": round(b, 4), "threshold": policy.perf_brier_max,
                                              "n": len(mat), "detected": b > policy.perf_brier_max}
        out["components"]["calibration_bias"] = {"statistic": round(bias, 4), "threshold": policy.bias_max_abs,
                                                 "n": len(mat), "detected": bias > policy.bias_max_abs}
        out["perf_drift"] = b > policy.perf_brier_max or bias > policy.bias_max_abs
    out["detected"] = bool(out["data_drift"] or out["perf_drift"])
    out["statistic"] = round(stat_max, 4)
    out["threshold"] = round(thr_used, 4) if thr_used else None
    return out
