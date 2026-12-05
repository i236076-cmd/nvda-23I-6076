# DECISIONS — alternatives, risks, debugging, policy rationale

All thresholds below are frozen in `src/nvda/config.py` (`Policy`, a frozen dataclass that is NOT read
from the environment), so runtime settings cannot change decision criteria during replay.

## 1. Data ingestion & validation
- Source: `all_stocks_5yr.csv` filtered to `Name == NVDA` → `data/nvda.csv` (1259 sessions,
  2013-02-08 … 2018-02-07). Prices used as supplied; no second split adjustment.
- Row rules (`data.validate_bar`): real ISO date; open/high/low/close finite and > 0;
  `low <= min(open, close)`, `max(open, close) <= high`, `high >= low`; volume a non-negative
  integer (0 allowed; negative/fractional rejected); booleans are not numbers; NaN rejected.
- Duplicates: identical copies collapse (logged); conflicting copies → the date is rejected
  (we cannot know which is correct, so we never guess).
- Snapshot handling: the latest snapshot is authoritative for its covered date range; dates in
  that range that are invalid are removed from history, older valid history is kept
  (`HistoryStore.merge`). The original received snapshot is archived unchanged per event.
- Abstention: `INVALID_DATA` if the as_of bar is invalid/missing, the latest snapshot date ≠ as_of,
  canonical hashing fails, or any invalid row lies inside the 21-session feature look-back window
  (features would silently span a hole). `INSUFFICIENT_DATA` if features cannot be computed.
  `MODEL_UNAVAILABLE` if no verified model loads. We never abstain for ordinary uncertainty.
- Malformed data is counted as a data-quality failure, not as drift (drift runs on validated rows only).

## 2. Features, label, leakage
- Label(t) = 1 iff next valid close > close(t), ties → 0. Final visible row has no label.
- Features (17) use only rows ≤ t: lagged log-returns (1–5), 5/10/20-day returns, 10/20-day
  volatility and ratio, high-low range, open-close return, volume z-score, 20-day MA gap,
  20/60-day UP fractions. Tested in `tests/test_leakage.py` (features identical when future rows are removed).
- `trained_through` = date of the latest observation used incl. the label row; always ≤ as_of.

## 3. Model selection & evaluation
- Alternatives compared by inner expanding-window walk-forward Brier on pre-holdout data:
  logistic regression C ∈ {0.001, 0.01, 0.1} (scaled) and shallow HistGradientBoosting.
  Chosen on dev data: **logreg C=0.001** (Brier 0.2468 vs 0.2484 / 0.2502 / 0.2503).
- Why Brier: the instructor's skill score is Brier relative to a 60-label base-rate baseline,
  and daily direction is close to a coin flip, so calibration matters more than accuracy.
  Strong regularisation keeps probabilities near a well-calibrated base rate with small,
  feature-driven tilts.
- Held-out (last 60 labelled sessions, model fitted only on earlier rows) on the full dev CSV:
  Brier **0.2423** vs baseline **0.2498**, accuracy 0.567, ROC-AUC 0.64. We also report balanced
  accuracy, log-loss and coverage. Honest limitation: edge is small; no guarantee of returns.
- Single model family in production; MLflow records every run (params, metrics, data hash,
  DVC version, artifact, gate decision, `deployed` tag).

## 4. Drift / bias policy
Reference = last 250 sessions of the serving model's training data; window = last 30 valid sessions.
- Returns KS and log-volume KS (two-sample): detected if D > max(1.628·√((n+m)/nm) [α=0.01], 0.25).
  The practical floor avoids alerting on tiny but "significant" shifts.
- Volatility ratio (recent/ref std of log returns): detected if > 2.0 or < 0.4.
- Performance/bias on matured labels only (≥10, window 20): rolling Brier > 0.30 (worse than a
  constant 0.5 forecast) or |mean(p) − mean(y)| > 0.25.
- Needs ≥15 recent returns, otherwise the check reports INSUFFICIENT_DATA.
- A **new actionable alert** = drift detected when the previous check was clean, or still detected
  after a 5-event cooldown. Each new alert automatically queues retraining (no human step).

## 5. Retraining, quality gate, promotion, fallback
- Retrain needs ≥250 labelled rows and ≥3 newly matured labels since the incumbent's cutoff;
  otherwise `RETRAIN_REQUESTED/BLOCKED_INSUFFICIENT_DATA` is recorded and the request stays pending
  and resumes automatically on later events. Retraining runs in a background thread; polling and
  submissions continue.
- Gate (all must pass): finite probabilities; 0.02 ≤ p ≤ 0.98 on holdout (no degenerate model);
  holdout Brier ≤ baseline Brier + 0.005; holdout Brier ≤ 0.26; and, when the incumbent has
  ≥10 truly out-of-sample holdout rows (after its own cutoff), candidate Brier ≤ incumbent + 0.005.
- Pass → artifact hash verified, `current.json` atomically replaced, serving model swapped in memory,
  PROMOTE evidence includes old/new version+hash and the serving version read back.
  Fail → REJECT, incumbent keeps serving. Training exceptions → `failed`.
- Fallback: on start-up, if the serving artifact is missing or its SHA-256 mismatches, the registry
  rolls back to the most recent previously promoted version (tested).

## 6. Submission reliability
- Payload persisted (`state/submissions/<session>/<event>.json`) before POST; receipt attached after.
- Transient (transport/429/5xx): identical retry with Retry-After or exponential backoff until the
  deadline. 401/403/422/409: logged, no blind retry, never a revised payload.
- Restart: an accepted event is never re-decided; a decided-but-unacknowledged event is retried
  with the identical payload (also allowed in CLOSED to recover the receipt).
- Central evidence goes through a durable outbox in a separate thread, so evidence upload never
  delays a prediction; receipts in `agent_receipts.jsonl`.

## 7. Service boundaries & alternatives considered
- One app container (agent thread + Flask API) keeps state consistent; MLflow UI, Prometheus,
  Alertmanager and Grafana are separate services. Airflow rejected (not required, heavy for 4 h).
- Own Prometheus exposition (`metrics.py`) instead of `prometheus_client` to keep the image small
  and the dependency surface minimal; format verified by Prometheus scraping.
- MLflow file store on the shared evidence volume (no extra DB) with an `mlflow ui` container.
- DVC remote = `./dvc-storage` committed in Git (packaged cache) so `dvc pull` works offline.

## 8. Risks
| Risk | Mitigation |
|---|---|
| Weak predictive signal | optimise Brier, gate vs baseline, report honestly |
| Malformed/repaired data | strict validation, authoritative snapshot merge, abstain |
| Network/server errors | bounded identical retries within deadline, durable store |
| Restart mid-event | persisted payload/receipt, idempotent handling |
| Drift false alarms | α=0.01 + practical floor + cooldown; malformed data excluded |
| Bad retrained model | fixed gate; incumbent fallback |
| Secret leakage | `.env` git-ignored, webhook injected at runtime, token never logged |

## 9. Debugging log
- Agent reported `BOOTSTRAPPING` instead of `WAITING` after first warm-up poll: state was set before
  bootstrap ran. Fixed ordering; covered by `test_waiting_then_prediction_contract`.
- GHCR rejects uppercase repository names (`nvda-23I-6076`) → CI lowercases the image name.
- (add further issues found during the lab here)

## Debugging log (environment)
- Host port conflicts: Prometheus is published on 9091 and Grafana on 3001 (container ports unchanged).
- Mock service: `healthcheck: disable: true`, because the inherited app healthcheck targets :8000.
- GitPython warning in the container: GIT_PYTHON_REFRESH=quiet. Pytest cache permission warning: `-p no:cacheprovider`.
- Final gate decision (data-v2): PASS -> nvda-v2 promoted (MLflow run d495300850244d4d975b7d56947c245f).
