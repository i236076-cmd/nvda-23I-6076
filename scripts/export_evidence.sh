#!/usr/bin/env bash
# Copy runtime evidence (model manifest, registry history, traces, MLflow store) from the
# named volume into ./evidence so it can be committed. Never copies .env or tokens.
set -euo pipefail
mkdir -p evidence/runtime_export
for f in model_manifest.json predictions.jsonl agent_events.jsonl agent_receipts.jsonl models/promotions.jsonl models/current.json; do
  docker compose cp "app:/evidence/$f" "evidence/runtime_export/$(echo $f | tr / _)" 2>/dev/null || true
done
docker compose cp app:/evidence/model_manifest.json evidence/model_manifest.json 2>/dev/null || true
for v in $(docker compose exec -T app sh -c 'ls /evidence/models | grep nvda-v' ); do
  docker compose cp "app:/evidence/models/$v/meta.json" "evidence/runtime_export/${v}_meta.json"
done
docker compose exec -T app python - > evidence/mlflow_runs.json <<'PY'
import json, mlflow
mlflow.set_tracking_uri("file:/evidence/mlruns")
runs = mlflow.search_runs(experiment_names=["nvda-direction"], output_format="list")
print(json.dumps([{"run_id": r.info.run_id, "name": r.info.run_name, "start": r.info.start_time,
                   "params": r.data.params, "metrics": r.data.metrics, "tags": {k: v for k, v in r.data.tags.items()
                   if not k.startswith("mlflow.")}} for r in runs], indent=1))
PY
grep -rl "hooks.slack.com" evidence && { echo "SECRET FOUND IN EVIDENCE - aborting"; exit 1; } || true
echo "exported to ./evidence"
ls -la evidence evidence/runtime_export
