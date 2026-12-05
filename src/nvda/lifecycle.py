"""Train -> register candidate -> quality gate -> promote or reject, with MLflow lineage."""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import pandas as pd

from . import metrics as M
from .config import POLICY, Policy
from .data import canonical_sha256
from .model import incumbent_oos_brier, quality_gate, train
from .registry import Registry


def frame_sha256(bars: pd.DataFrame) -> str:
    return canonical_sha256(bars[["date", "open", "high", "low", "close", "volume"]].to_dict("records"))


def _mlflow_log(uri: str, result, meta: dict, gate: dict, tags: dict) -> str | None:
    if not uri:
        return None
    try:
        import mlflow
    except ImportError:
        return None
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=meta["model_version"]) as run:
            mlflow.log_params({**{k: v for k, v in result.params.items() if k != "features"},
                               "n_features": len(result.params["features"].split(",")),
                               "trained_through": result.trained_through, "first_date": result.first_date,
                               "n_train": result.n_train})
            mlflow.log_metrics({f"holdout_{k}": v for k, v in result.metrics.items() if isinstance(v, (int, float))})
            mlflow.log_metrics({f"baseline_{k}": v for k, v in result.baseline_metrics.items() if isinstance(v, (int, float))})
            mlflow.log_metrics({f"select_{k}": v for k, v in result.selection.items()})
            mlflow.set_tags({**{k: str(v) for k, v in tags.items()},
                             "model_version": meta["model_version"], "model_sha256": meta["model_sha256"],
                             "data_sha256": meta.get("data_sha256"), "gate_passed": str(gate["passed"])})
            mlflow.log_artifact(meta["model_path"], artifact_path="model")
            mlflow.log_dict(gate, "quality_gate.json")
            mlflow.log_dict({k: v for k, v in meta.items() if k != "reference"}, "meta.json")
            return run.info.run_id
    except Exception as e:  # noqa: BLE001 - MLflow must never break serving
        print(f"[mlflow] logging failed: {e}", flush=True)
        return None


def _mlflow_tag(uri: str, run_id: str | None, key: str, value: str):
    if not (uri and run_id):
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.MlflowClient().set_tag(run_id, key, value)
    except Exception:  # noqa: BLE001
        pass


def run_training(bars: pd.DataFrame, registry: Registry, *, trigger: dict, data_version: str,
                 mlflow_uri: str = "", log=lambda *a, **k: None, policy: Policy = POLICY,
                 trainer=train, bootstrap: bool = False) -> dict:
    """Full lifecycle. `log(action, outcome, details, model_version)` records agent events."""
    data_sha = frame_sha256(bars)
    incumbent, inc_meta = registry.model, registry.meta
    try:
        result = trainer(bars, policy)
    except Exception as e:  # noqa: BLE001
        M.RETRAINS.inc(outcome="failed")
        log("TRAIN", "FAILED", {"error": str(e)[:500], "trigger": trigger, "data_version": data_version,
                                "data_sha256": data_sha}, registry.version)
        return {"outcome": "failed", "error": str(e), "trace": traceback.format_exc()[-1500:]}
    meta = registry.save_candidate(result, {"data_sha256": data_sha, "data_version": data_version,
                                            "trigger": trigger, "label_cutoff": result.trained_through})
    log("TRAIN", "COMPLETED", {"candidate_version": meta["model_version"], "candidate_sha256": meta["model_sha256"],
                               "family": result.family, "selection_brier": result.selection,
                               "data_version": data_version, "data_sha256": data_sha,
                               "label_cutoff": result.trained_through, "n_train": result.n_train,
                               "trigger_evidence_id": trigger.get("evidence_id"), "trigger": trigger},
        registry.version)
    inc_oos = incumbent_oos_brier(incumbent, inc_meta.get("trained_through") if inc_meta else None,
                                  bars, result.holdout_dates)
    passed, gate = quality_gate(result.metrics, result.baseline_metrics, inc_oos, policy, result.holdout_probs)
    gate.update({"candidate_version": meta["model_version"], "incumbent_version": registry.version,
                 "candidate_metrics": result.metrics, "baseline_metrics": result.baseline_metrics})
    log("QUALITY_CHECK", "PASS" if passed else "FAIL", gate, registry.version)
    run_id = _mlflow_log(mlflow_uri, result, meta, gate, {"trigger": trigger.get("type", "manual"),
                                                         "data_version": data_version})
    meta["mlflow_run_id"] = run_id
    meta["quality_gate"] = gate
    Path(meta["model_path"]).with_name("meta.json").write_text(json.dumps(meta, indent=2))
    if passed or (bootstrap and incumbent is None):
        old_v, old_sha = registry.version, (inc_meta or {}).get("model_sha256")
        rec = registry.promote(meta["model_version"], reason="gate passed" if passed else
                               "bootstrap: no incumbent, deployed despite gate fail (flagged)", gate=gate)
        serving = registry.version
        M.RETRAINS.inc(outcome="promoted")
        _mlflow_tag(mlflow_uri, run_id, "deployed", "true")
        log("PROMOTE", "DEPLOYED" if serving == meta["model_version"] else "PROMOTE_MISMATCH",
            {"old_version": old_v, "old_sha256": old_sha, "new_version": meta["model_version"],
             "new_sha256": meta["model_sha256"], "serving_version_after": serving,
             "serving_verified": serving == meta["model_version"], "mlflow_run_id": run_id,
             "gate_passed": passed, "promotion_record": rec["timestamp_utc"]}, serving)
        return {"outcome": "promoted", "version": meta["model_version"], "gate": gate, "mlflow_run_id": run_id}
    registry.record_rejection(meta["model_version"], "quality gate failed", gate)
    M.RETRAINS.inc(outcome="rejected")
    _mlflow_tag(mlflow_uri, run_id, "deployed", "false")
    log("REJECT", "KEPT_INCUMBENT", {"candidate_version": meta["model_version"], "serving_version": registry.version,
                                     "failed_checks": [k for k, v in gate["checks"].items() if not v],
                                     "mlflow_run_id": run_id}, registry.version)
    return {"outcome": "rejected", "version": meta["model_version"], "gate": gate, "mlflow_run_id": run_id}


def dvc_revision(dataset_path: Path) -> str:
    """Return md5 recorded in the .dvc file next to the dataset (if present) else 'untracked'."""
    for cand in (Path(str(dataset_path) + ".dvc"), Path("/app/data/nvda.csv.dvc"), Path("data/nvda.csv.dvc")):
        if cand.exists():
            for line in cand.read_text().splitlines():
                if "md5:" in line:
                    return "dvc-md5:" + line.split("md5:")[1].strip()
    return os.environ.get("DATA_VERSION", "untracked")
