# Individualized engineering exercise

## Exercise as issued
> Add an optional "Get notified" popup. A customer enters a webhook URL and receives each new prediction there. Everything is additive and off by default.

## Design
- **New module `src/nvda/notify.py`** (`Notifier`) plus 4 new API routes. No existing route, payload, policy or threshold changed.
- **Off by default:** enabled only with `NOTIFY_ENABLED=true` (documented in `.env.example`, default `false`). When off, `/notify*` returns 404 `DISABLED` and `publish()` is a no-op, so the agent behaves exactly as before.
- **Popup:** `GET /notify` serves a small page with a **Get notified** button that opens a modal dialog. The customer enters an https webhook URL and clicks Subscribe or Unsubscribe.
- **API:** `POST /notify/subscribe {"url": ...}`, `POST /notify/unsubscribe`, `GET /notify/status` (returns only the count, never customer URLs).
- **Delivery:** after each new prediction has been persisted **and submitted**, the agent calls `notifier.publish(payload)`. A background worker POSTs JSON `{"type":"nvda.prediction", roll_no, session_id, event_id, symbol, as_of, target_date, status, direction, probability_up, model_version, trained_through, drift_detected, reason_code}` with a 3 s timeout. Abstentions are sent too, with status `ABSTAINED`.
- **Isolation from the graded path:** delivery is asynchronous and wrapped so that it never raises. A slow or broken customer webhook cannot delay, change or block `POST /v1/predictions`.
- **Idempotence:** a persisted ledger (`state/notify_sent.json`) of `(url, session, event)` means duplicate polls and restarts never re-send. Subscribers persist in `state/notify_subscribers.json` on the evidence volume.
- **Security:** https only. URLs with embedded credentials are rejected. SSRF guard: the host is resolved and loopback, private, link-local (e.g. 169.254.169.254 cloud metadata), reserved and multicast targets are rejected. Redirects are not followed. At most 50 subscribers. Payload hashes and all tokens are never sent; the market API token is never involved.
- **Observability:** `nvda_notifications_total{outcome="sent|failed"}` and `nvda_notify_subscribers`.

## Diagnosis / risks considered
| Risk | Mitigation |
|---|---|
| Customer webhook slow or down blocks the graded submission | Async worker, 3 s timeout, publish after submit, never raises |
| SSRF to internal services or cloud metadata | https only, DNS resolution plus private-IP block, no redirects |
| Duplicate notifications on re-poll or restart | Persisted sent-ledger keyed by url+session+event |
| Leaking secrets | Public field allow-list only; token never in the message |
| Behaviour change when unused | Feature flag defaults to off; all 24 original tests unchanged and passing |
| Freeze rule (no policy changes) | Prediction logic, thresholds and quality gate untouched |

## Verification
New tests in `tests/test_notify.py` (4 tests; whole suite **28 passed**, the original 24 untouched):
1. `test_disabled_by_default`: the flag defaults to off, `/notify` and `/notify/subscribe` return 404, and `/health` is unchanged.
2. `test_url_validation_blocks_unsafe_targets`: http, ftp, credentials and `None` are rejected; 127.0.0.1, 10.x, 192.168.x, 169.254.169.254 and ::1 are blocked; unsubscribe works.
3. `test_publish_sends_public_fields_once_and_survives_failures`: one delivery per event, hashes not leaked, the ledger survives restart, a broken webhook does not raise, and the disabled notifier is a no-op.
4. `test_enabled_end_to_end_does_not_change_submissions`: against the mock instructor API, events 1–3 (including the malformed-data abstention) each produce exactly one notification, while every graded submission keeps the exact contract and is accepted.

How to try it:
```bash
# in .env: NOTIFY_ENABLED=true
docker compose up -d --build app
# browser: http://localhost:8000/notify  -> click "Get notified"
curl -s -X POST localhost:8000/notify/subscribe -H 'Content-Type: application/json' \
     -d '{"url":"https://webhook.site/<your-id>"}'
curl -s localhost:8000/notify/status
```
Graded replay keeps `NOTIFY_ENABLED=false` (the default), so nothing changes there.
