"""Training, chronological evaluation and the promotion quality gate."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import POLICY, Policy
from .features import FEATURES, baseline_prob, build_features, labelled

warnings.filterwarnings("ignore", category=UserWarning)

# candidate model families/hyper-parameters compared by inner walk-forward Brier
CANDIDATES = {
    "logreg_C0.001": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=2000)),
    "logreg_C0.01": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)),
    "logreg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    "hgb_d2": lambda: HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=100,
                                                     min_samples_leaf=40, random_state=0),
}
RANDOM_STATE = 0


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def score(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    m = {"brier": brier(p, y), "accuracy": float(accuracy_score(y, p > 0.5)), "n": int(len(y)),
         "mean_prob": float(p.mean()), "up_rate": float(y.mean())}
    if len(set(y)) == 2:
        m["balanced_accuracy"] = float(balanced_accuracy_score(y, p > 0.5))
        m["roc_auc"] = float(roc_auc_score(y, p))
        m["log_loss"] = float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
    return m


def rolling_baseline(y_all: np.ndarray, start: int, window: int = 60) -> np.ndarray:
    """Causal baseline for rows start.. using only labels strictly before each row."""
    return np.array([baseline_prob(y_all[:i], window) for i in range(start, len(y_all))])


def walk_forward(make, X, y, first: int, step: int = 20) -> np.ndarray:
    """Expanding-window, past-only out-of-sample predictions for rows first..end."""
    preds = []
    for s in range(first, len(y), step):
        m = make()
        m.fit(X[:s], y[:s])
        preds.append(m.predict_proba(X[s:s + step])[:, 1])
    return np.concatenate(preds) if preds else np.array([])


@dataclass
class TrainResult:
    model: object
    family: str
    params: dict
    metrics: dict                     # holdout metrics (candidate trained on pre-holdout rows)
    baseline_metrics: dict
    selection: dict                   # inner walk-forward Brier per candidate family
    trained_through: str              # latest date of any observation used, incl. label
    first_date: str
    n_train: int
    holdout_dates: list = field(default_factory=list)
    holdout_probs: list = field(default_factory=list)
    holdout_labels: list = field(default_factory=list)
    reference: dict = field(default_factory=dict)   # drift reference distributions


def train(bars: pd.DataFrame, policy: Policy = POLICY, force_family: str | None = None) -> TrainResult:
    """Leakage-safe training on valid bars (sorted). Raises ValueError if insufficient data."""
    feat = build_features(bars)
    lab = labelled(feat)
    if len(lab) < policy.min_train_rows:
        raise ValueError(f"insufficient labelled rows: {len(lab)} < {policy.min_train_rows}")
    X, y = lab[FEATURES].values, lab["label"].values
    H = min(policy.gate_holdout, len(lab) // 5)
    split = len(lab) - H
    # 1) model selection on pre-holdout rows only (inner walk-forward over last 40%)
    inner_first = max(int(split * 0.6), 100)
    selection = {}
    for name, make in CANDIDATES.items():
        if force_family and name != force_family:
            continue
        p = walk_forward(make, X[:split], y[:split], inner_first)
        selection[name] = brier(p, y[inner_first:split])
    family = min(selection, key=selection.get)
    # 2) honest holdout: fit on pre-holdout, score last H rows (gate evidence)
    m_hold = CANDIDATES[family]()
    m_hold.fit(X[:split], y[:split])
    p_hold = m_hold.predict_proba(X[split:])[:, 1]
    base_hold = rolling_baseline(y, split, policy.baseline_window)
    # 3) final model refit on all labelled rows
    model = CANDIDATES[family]()
    model.fit(X, y)
    lr = np.log(bars["close"].astype(float) / bars["close"].astype(float).shift(1)).dropna()
    ref = bars.tail(250)
    return TrainResult(
        model=model, family=family,
        params={"family": family, "features": ",".join(FEATURES), "holdout": H,
                "inner_first": inner_first, "random_state": RANDOM_STATE},
        metrics=score(p_hold, y[split:]),
        baseline_metrics=score(base_hold, y[split:]),
        selection=selection,
        trained_through=str(lab["label_date"].iloc[-1]),
        first_date=str(lab["date"].iloc[0]),
        n_train=int(len(lab)),
        holdout_dates=[str(d) for d in lab["date"].iloc[split:]],
        holdout_probs=[float(v) for v in p_hold],
        holdout_labels=[float(v) for v in y[split:]],
        reference={
            "returns": [round(float(v), 6) for v in lr.tail(250)],
            "log_volume": [round(float(v), 6) for v in np.log1p(ref["volume"].astype(float))],
        },
    )


def predict_proba(model, bars: pd.DataFrame) -> float | None:
    feat = build_features(bars)
    last = feat.iloc[[-1]]
    if last[FEATURES].isna().any(axis=None):
        return None
    p = float(model.predict_proba(last[FEATURES].values)[0, 1])
    return p if np.isfinite(p) else None


def incumbent_oos_brier(incumbent, incumbent_cutoff: str | None, bars: pd.DataFrame, holdout_dates) -> dict | None:
    """Score the incumbent ONLY on holdout rows strictly after its own training cutoff."""
    if incumbent is None or incumbent_cutoff is None:
        return None
    lab = labelled(build_features(bars))
    rows = lab[lab["date"].isin(holdout_dates) & (lab["date"] >= incumbent_cutoff)]
    if len(rows) == 0:
        return {"n": 0}
    p = incumbent.predict_proba(rows[FEATURES].values)[:, 1]
    return {**score(p, rows["label"].values), "dates": [rows["date"].iloc[0], rows["date"].iloc[-1]]}


def quality_gate(metrics: dict, baseline: dict, incumbent_oos: dict | None, policy: Policy = POLICY,
                 holdout_probs=None) -> tuple[bool, dict]:
    """Fixed, measurable promotion criteria. Returns (passed, per-check details)."""
    probs = np.asarray(holdout_probs if holdout_probs is not None else [metrics.get("mean_prob", 0.5)])
    checks = {
        "finite_probs": bool(np.all(np.isfinite(probs)) and probs.size > 0),
        "non_degenerate": bool(probs.size > 0 and probs.min() >= policy.gate_prob_min
                               and probs.max() <= policy.gate_prob_max),
        "beats_baseline": metrics["brier"] <= baseline["brier"] + policy.gate_margin_vs_baseline,
        "abs_brier": metrics["brier"] <= policy.gate_abs_brier_max,
    }
    if incumbent_oos and incumbent_oos.get("n", 0) >= policy.gate_min_incumbent_oos:
        checks["not_worse_than_incumbent"] = metrics["brier"] <= incumbent_oos["brier"] + policy.gate_margin_vs_incumbent
    details = {
        "candidate_brier": metrics["brier"], "baseline_brier": baseline["brier"],
        "incumbent_oos_brier": (incumbent_oos or {}).get("brier"),
        "incumbent_oos_n": (incumbent_oos or {}).get("n", 0),
        "criteria": {
            "beats_baseline": f"brier <= baseline + {policy.gate_margin_vs_baseline}",
            "abs_brier": f"brier <= {policy.gate_abs_brier_max}",
            "non_degenerate": f"{policy.gate_prob_min} <= p <= {policy.gate_prob_max}",
            "not_worse_than_incumbent": f"brier <= incumbent_oos + {policy.gate_margin_vs_incumbent} (if n>={policy.gate_min_incumbent_oos})",
        },
        "checks": {k: bool(v) for k, v in checks.items()},
    }
    passed = all(checks.values())
    details["passed"] = passed
    return passed, details
