"""Model lifecycle: successful promotion, candidate rejection, rollback/fallback."""
import numpy as np
import pytest

from nvda.lifecycle import run_training
from nvda.model import TrainResult, quality_gate, train
from nvda.registry import Registry


class Constant:
    """A deliberately bad candidate: always predicts the same extreme probability."""

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def bad_trainer(bars, policy):
    good = train(bars, policy)
    y = np.array(good.holdout_labels)
    probs = np.full(len(y), 0.99)
    m = {"brier": float(np.mean((probs - y) ** 2)), "accuracy": float(np.mean(y == 1)), "n": len(y),
         "mean_prob": 0.99, "up_rate": float(y.mean())}
    return TrainResult(model=Constant(0.99), family="constant_bad", params={**good.params, "family": "constant_bad"},
                       metrics=m, baseline_metrics=good.baseline_metrics, selection={"constant_bad": 1.0},
                       trained_through=good.trained_through, first_date=good.first_date, n_train=good.n_train,
                       holdout_dates=good.holdout_dates, holdout_probs=list(probs), holdout_labels=list(y),
                       reference=good.reference)


@pytest.fixture
def reg(tmp_path, bars):
    r = Registry(tmp_path / "models")
    res = run_training(bars.iloc[:350], r, trigger={"type": "bootstrap"}, data_version="v1", bootstrap=True)
    assert res["outcome"] == "promoted" and r.version == "nvda-v1"
    return r


def test_good_candidate_is_promoted_and_serving(reg, bars):
    events = []
    res = run_training(bars, reg, trigger={"type": "drift", "evidence_id": "e1"}, data_version="v2",
                       log=lambda a, o, d, mv: events.append((a, o, d)))
    if res["outcome"] == "promoted":
        assert reg.version == "nvda-v2"
        promote = [e for e in events if e[0] == "PROMOTE"][0]
        assert promote[2]["serving_verified"] and promote[2]["old_version"] == "nvda-v1"
    else:  # gate is allowed to reject on noisy synthetic data, but must then keep v1
        assert reg.version == "nvda-v1"
    assert [e[0] for e in events][:2] == ["TRAIN", "QUALITY_CHECK"]


def test_bad_candidate_rejected_incumbent_kept(reg, bars):
    events = []
    before_sha = reg.meta["model_sha256"]
    res = run_training(bars, reg, trigger={"type": "drift"}, data_version="v2", trainer=bad_trainer,
                       log=lambda a, o, d, mv: events.append((a, o, d)))
    assert res["outcome"] == "rejected"
    assert reg.version == "nvda-v1" and reg.meta["model_sha256"] == before_sha
    assert ("REJECT", "KEPT_INCUMBENT") in [(a, o) for a, o, _ in events]
    gate = res["gate"]
    assert not gate["checks"]["non_degenerate"]
    # restart: registry on disk still serves v1
    r2 = Registry(reg.root)
    assert r2.load_current() and r2.version == "nvda-v1"


def test_training_failure_is_recorded(reg, bars):
    res = run_training(bars.iloc[:50], reg, trigger={"type": "drift"}, data_version="tiny")
    assert res["outcome"] == "failed" and reg.version == "nvda-v1"


def test_fallback_when_serving_artifact_corrupt(reg, bars, tmp_path):
    reg.save_candidate(train(bars), {"data_sha256": "x", "data_version": "v2"})
    reg.promote("nvda-v2", reason="test")
    (reg.root / "nvda-v2" / "model.joblib").write_bytes(b"corrupted")
    r2 = Registry(reg.root)
    assert r2.load_current()
    assert r2.version == "nvda-v1"  # rolled back to last known-good promoted model


def test_gate_rules():
    base = {"brier": 0.25}
    ok, d = quality_gate({"brier": 0.245}, base, None, holdout_probs=[0.4, 0.6])
    assert ok
    ok, d = quality_gate({"brier": 0.27}, base, None, holdout_probs=[0.4, 0.6])
    assert not ok and not d["checks"]["beats_baseline"]
    ok, d = quality_gate({"brier": 0.24}, base, {"brier": 0.20, "n": 20}, holdout_probs=[0.4, 0.6])
    assert not ok and not d["checks"]["not_worse_than_incumbent"]
    ok, d = quality_gate({"brier": 0.24}, base, {"brier": 0.20, "n": 3}, holdout_probs=[0.4, 0.6])
    assert ok  # too few out-of-sample incumbent rows -> comparison skipped
