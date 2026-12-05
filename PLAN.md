# PLAN — NVDA Market Intelligence (roll 23I-6076)

## v1 — initial plan
Goal: a self-operating service that, for each instructor OPEN event, fetches NVDA bars, validates
them, checks drift, predicts P(next close > today close), submits with a receipt, and
retrains/promotes/rejects models automatically. Offline mode uses only the local CSV.

### Architecture (package src/nvda, one app container)
- config.py: env runtime config + frozen decision policy
- data.py: ingestion, validation, canonical SHA-256, history merge
- features.py: past-only features + next-day label
- model.py: training, walk-forward evaluation, quality gate
- registry.py: versioned models, serving pointer, promotion history, rollback
- lifecycle.py: train -> gate -> promote/reject with MLflow lineage
- drift.py: KS test on returns/volume, volatility ratio, rolling Brier on matured labels
- client.py / agent.py: authenticated polling, decide, submit, retrain
- api.py / metrics.py: REST API :8000 + Prometheus metrics
- mock_server.py: my own mock of the instructor API for testing

### Services (Docker Compose)
app, mlflow, prometheus, alertmanager (Slack), grafana, mock (dev only)

### Order of work
1 setup+plan, 2 data+features+model, 3 registry+drift+lifecycle, 4 agent+API+mock, 5 tests,
6 Docker/Compose, 7 monitoring+Slack, 8 CI/GHCR, 9 DVC+MLflow runs, 10 docs+submission, challenge.md when issued.

### Risks
- Daily direction ~ coin flip -> optimise Brier/calibration, compare with base-rate baseline
- Malformed replay data -> strict validation, abstain instead of fabricating
- Restart mid-event -> persist payload before POST, identical retry only
- Retraining must not block polling -> background thread
- Secrets -> .env ignored by git, Slack webhook only at runtime

## Evolution log
- 11:10 v1 plan committed.
- 11:36 steps 2-7 committed; tests delegated to CI while local pip installs
- 11:38 CI run #1 green (24 tests, image build, GHCR publish). Slow lab network: tests delegated to CI,
  app image pulled from GHCR instead of local build.
- 11:50 Stack up offline on data snapshot v1 (rows through 2017-02-09); bootstrap model nvda-v1 trained; make test 24 passed in container.
- 11:55 Plan change: MLflow UI container (~1 GB) skipped on slow network; runs still logged to file store and exported to evidence/mlflow_runs.json.
- 11:57 Mock replay rehearsal started (12 events, malformed bar, regime shift, 503 retry) to produce drift/retrain/Slack evidence.
