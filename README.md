# nvda-23I-6076 — NVDA Market Intelligence (MLOps)

Self-operating service that estimates **P(NVDA closes higher next session)**, submits it to the
instructor API for every replay event, monitors data quality/drift, and retrains/promotes/rejects
models automatically. Simulated research service — not investment advice, no trading.

## Quick start
```bash
cp .env.example .env          # set ROLL_NO, SLACK_WEBHOOK_URL (private)
docker compose up --build -d  # app :8000, MLflow :5000, Prometheus :9091, Alertmanager :9093, Grafana :3001
make test                     # pytest inside the running app container
make train                    # train -> quality gate -> promote/reject (MLflow run)
curl localhost:8000/health ; curl localhost:8000/ready ; curl localhost:8000/agent/status
```
Modes (configuration-only switch, same command):
- `DATA_MODE=offline` — uses `DATASET_PATH` only, never contacts the instructor API.
- `DATA_MODE=replay` — the agent starts polling `MARKET_API_URL` automatically; missing
  `MARKET_API_URL/MARKET_API_TOKEN/SESSION_ID` stops start-up with a clear error.

Local replay rehearsal with the student mock:
```bash
# in .env: DATA_MODE=replay MARKET_API_URL=http://mock:9000 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01
docker compose --profile mock up --build -d && docker compose logs -f app
curl localhost:9000/mock/state
```
Data: `dvc pull` restores `data/nvda.csv` from the committed `dvc-storage/` remote;
`git checkout data-v1 && dvc pull` gives the initial snapshot.

## Architecture
```
instructor API  <--poll GET /v1/session, /v1/bars--  [agent thread] --POST predictions/agent-events-->
                                                         |  validate -> drift -> predict/abstain -> submit
                                                         |  drift alert -> background retrain -> gate -> promote/reject
 /evidence volume: snapshots, predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl,
                   state/ (submissions, outbox, history), models/ (registry), mlruns/ (MLflow)
 [Flask API :8000] /health /ready /prediction/latest /metrics /agent/status /model
 Prometheus -> Alertmanager -> Slack ; Grafana dashboard "NVDA Market Intelligence — Operations"
```
| Module | Role |
|---|---|
| `config.py` | env settings + frozen `Policy` |
| `data.py` | validation, canonical SHA-256, snapshot/history merge |
| `features.py`, `model.py` | past-only features, walk-forward selection, quality gate |
| `registry.py`, `lifecycle.py` | versioned artifacts, promotion/rejection/rollback, MLflow |
| `drift.py` | KS/volatility data drift + matured-label Brier/bias |
| `agent.py`, `client.py`, `evidence.py` | event loop, retries, durable receipts/outbox |
| `api.py`, `metrics.py`, `main.py` | REST API + Prometheus exposition |
| `mock_server.py` | mock instructor API with malformed data / regime shift / 503 injection |

Agent states: `STARTING, BOOTSTRAPPING, IDLE_OFFLINE, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED,
CONFIG_ERROR, ERROR`. Actions follow the contract enum (FETCH … ERROR).

## Tests (`make test` / `make test-local`)
data quality, date/label leakage, prediction contract, duplicates/idempotence/restart,
abstention on malformed data, drift → retrain, promotion, rejection, failure and rollback.

## Limitations
Daily direction is close to random; the model's edge over the base rate is small and unstable.
Probabilities are estimates, not guarantees. Drift detection needs ≥15 recent sessions and
performance checks ≥10 matured labels. No external data, no intraday data, no returns guarantee.
See `DECISIONS.md` for rationale and `PLAN.md` for plan evolution.

## Hosted page (public, available 7+ days)
**https://muneeb6076-nvda-23i-6076.static.hf.space**

- Static evidence page: headline results, DVC versions, MLflow runs and the quality-gate decision, the mock replay summary, and screenshots of Grafana, Prometheus alerts and Slack.
- **"Try the model" box:** upload or paste daily OHLCV CSV (or click *Use sample NVDA data*) to get P(next close > last close) from the promoted model **nvda-v2** (logreg C=0.001). The model runs in the browser and matches the Python service exactly (56.75% UP on the full NVDA sample).
- The full backend (Flask API + agent, Prometheus, Alertmanager, Grafana) is deployed with Docker Compose (`docker compose up -d`) using the CI-built image `ghcr.io/i236076-cmd/nvda-23i-6076:latest`. Free hosts require a card or a paid plan for containers, so the public link is the static page. No tokens or Slack secrets are on the hosted page.

## Submission
- Name: Sardar Muneeb Ur Rehman, Roll 23I-6076, Section A
- Repo: https://github.com/i236076-cmd/nvda-23I-6076
- Hosted page: https://muneeb6076-nvda-23i-6076.static.hf.space

## Limitations (commercial)
- Predictions are probabilities with real uncertainty: holdout Brier 0.242 is only slightly better than the 0.250 base rate. This is **not investment advice and there is no guarantee of returns**.
- Uses daily bars only (no news or fundamentals); data availability depends on the replay API, and bad snapshots cause abstention, never imputation.
- Market regimes drift: drift checks trigger retraining, but a new regime can degrade accuracy before enough labels mature.
- `evidence/*.jsonl` at the top level currently holds the **mock replay rehearsal**; the graded live replay evidence is exported after the replay session.

## Optional: "Get notified" customer webhooks (challenge.md)
Off by default (`NOTIFY_ENABLED=false`). When enabled, `GET /notify` shows a **Get notified** popup. Customers register an https webhook and receive each new prediction as JSON. Delivery is async, deduplicated and SSRF-guarded, and it never affects graded submissions. See `challenge.md`.
