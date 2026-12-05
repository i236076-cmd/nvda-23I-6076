"""`make train`: train a candidate on the dev CSV (offline) or on currently visible replay
history, push it through the same quality gate, and promote or reject it.

Usage: python -m nvda.train [--data PATH] [--data-version LABEL] [--manifest OUT.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_settings
from .data import HistoryStore, load_csv
from .evidence import JsonlLog, utcnow
from .lifecycle import dvc_revision, run_training
from .registry import Registry


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV path (default: DATASET_PATH, or replay history in replay mode)")
    ap.add_argument("--data-version", help="label recorded in MLflow/manifest (default: DVC md5)")
    ap.add_argument("--manifest", help="write model manifest JSON here")
    a = ap.parse_args(argv)
    s = load_settings()
    reg = Registry(s.model_dir)
    reg.load_current()
    hist_file = s.evidence_path / "state" / "history.json"
    if a.data:
        bars, rep, _ = load_csv(a.data)
        source, version = a.data, a.data_version or dvc_revision(Path(a.data))
    elif s.replay and hist_file.exists():
        bars = HistoryStore(hist_file).frame()
        source, version = str(hist_file), a.data_version or "replay-visible-history"
    else:
        bars, rep, _ = load_csv(s.dataset_path)
        source, version = str(s.dataset_path), a.data_version or dvc_revision(s.dataset_path)
    log = JsonlLog(s.evidence_path / "agent_events.jsonl")

    def trace(action, outcome, details, mv):
        log.append({"timestamp_utc": utcnow(), "roll_no": s.roll_no, "session_id": s.session_id or None,
                    "event_id": None, "action": action, "outcome": outcome, "model_version": mv,
                    "details": details})
        print(f"[train] {action}: {outcome}", flush=True)

    res = run_training(bars, reg, trigger={"type": "manual", "source": source}, data_version=version,
                       mlflow_uri=s.mlflow_tracking_uri, log=trace, bootstrap=True)
    print(json.dumps({k: v for k, v in res.items() if k != "trace"}, indent=2, default=str))
    if reg.meta:
        manifest = {
            "model_version": reg.meta["model_version"], "model_path": reg.meta["model_path"],
            "model_sha256": reg.meta["model_sha256"], "family": reg.meta["family"],
            "trained_through": reg.meta["trained_through"], "data_sha256": reg.meta["data_sha256"],
            "data_version": reg.meta["data_version"], "mlflow_run_id": reg.meta.get("mlflow_run_id"),
            "validation_metrics": reg.meta["holdout_metrics"], "baseline_metrics": reg.meta["baseline_metrics"],
            "quality_gate": reg.meta.get("quality_gate"), "last_training_outcome": res["outcome"],
        }
        out = Path(a.manifest) if a.manifest else s.evidence_path / "model_manifest.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2))
        print(f"[train] manifest -> {out}")
    return 0 if res["outcome"] in ("promoted", "rejected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
