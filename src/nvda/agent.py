"""Operational agent: a deterministic decision policy that observes the session/data/monitoring
state and chooses tools (FETCH, VALIDATE, DRIFT_CHECK, PREDICT/ABSTAIN, SUBMIT, RETRAIN ...).

States: STARTING, BOOTSTRAPPING, IDLE_OFFLINE, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED,
CONFIG_ERROR, ERROR.  Every action is traced to agent_events.jsonl (and, in replay, to the
central /v1/agent-events endpoint through a durable outbox).
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from datetime import datetime, timezone

import numpy as np

from . import metrics as M
from .client import TRANSIENT, MarketClient
from .config import POLICY, SCHEMA_VERSION, SYMBOL, Settings
from .data import HistoryStore, canonical_sha256, load_csv, validate_snapshot
from .drift import check_drift
from .evidence import JsonlLog, Outbox, SubmissionStore, atomic_write_json, utcnow
from .features import build_features, labelled
from .lifecycle import dvc_revision, run_training
from .model import predict_proba
from .notify import Notifier
from .registry import Registry

CENTRAL_ACTIONS = {"VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
                   "PROMOTE", "REJECT", "ABSTAIN", "ERROR"}
FATAL_HTTP = {400, 401, 403, 404, 409, 413, 422}
MAX_EVIDENCE_BYTES = 60_000


def parse_utc(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None,
                 sleep=time.sleep, now=time.time):
        self.s = settings
        self.sleep, self.now = sleep, now
        ev = settings.evidence_path
        ev.mkdir(parents=True, exist_ok=True)
        self.state_dir = ev / "state"
        self.snap_dir = ev / "snapshots"
        self.pred_log = JsonlLog(ev / "predictions.jsonl")
        self.agent_log = JsonlLog(ev / "agent_events.jsonl")
        self.receipt_log = JsonlLog(ev / "agent_receipts.jsonl")
        self.store = SubmissionStore(self.state_dir / "submissions")
        self.outbox = Outbox(self.state_dir / "outbox")
        self.registry = Registry(settings.model_dir)
        self.history = HistoryStore(self.state_dir / "history.json")
        self.tracked_file = self.state_dir / "tracked_predictions.json"
        self.state_file = self.state_dir / "agent_state.json"
        self.latest_file = self.state_dir / "latest_prediction.json"
        self.tracked: list[dict] = json.loads(self.tracked_file.read_text()) if self.tracked_file.exists() else []
        self.astate: dict = json.loads(self.state_file.read_text()) if self.state_file.exists() else {
            "pending_retrain": None, "last_drift": False, "events_since_alert": 0,
            "events_processed": 0, "blocked_logged_for": None}
        if settings.replay and client is None:
            client = MarketClient(settings.market_api_url, settings.market_api_token)
        self.client = client
        self.latest_payload = json.loads(self.latest_file.read_text()) if self.latest_file.exists() else None
        self.status = {"roll_no": settings.roll_no, "last_event_id": None, "state": "STARTING",
                       "last_action": None, "model_version": None, "drift_detected": None,
                       "last_receipt_id": None, "mode": settings.data_mode}
        if self.latest_payload:
            self.status["last_event_id"] = self.latest_payload.get("event_id")
        self.session_id: str | None = settings.session_id or None
        self.evidence_deadline: float | None = None
        self.stop_event = threading.Event()
        self._retrain_thread: threading.Thread | None = None
        self._current_mtime = None
        self.ready = False
        self.notifier = Notifier.from_env(self.state_dir)  # optional, OFF by default

    # ------------------------------------------------------------------ tracing
    def log(self, action, outcome, details=None, model_version="__serving__", event_id=None,
            central=True) -> str | None:
        mv = self.registry.version if model_version == "__serving__" else model_version
        rec = {"timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": self.session_id,
               "event_id": event_id, "action": action, "outcome": str(outcome), "model_version": mv,
               "details": details or {}}
        evidence_id = None
        if self.s.replay and central and action in CENTRAL_ACTIONS and self.session_id:
            evidence_id = f"{event_id or 'session'}-{action.lower()}-{self.outbox.next_seq():06d}"[:128]
            env = {"schema_version": SCHEMA_VERSION, "roll_no": self.s.roll_no, "session_id": self.session_id,
                   "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": rec["timestamp_utc"],
                   "action": action, "outcome": str(outcome), "model_version": mv,
                   "details": json.loads(json.dumps(details or {}, default=str))}
            if len(json.dumps(env).encode()) > MAX_EVIDENCE_BYTES:
                env["details"] = {"truncated": True, "summary": json.dumps(details, default=str)[:20000]}
            self.outbox.put(env)
            rec["evidence_id"] = evidence_id
        self.agent_log.append(rec)
        self.status["last_action"] = action
        return evidence_id

    def _save_state(self):
        atomic_write_json(self.state_file, self.astate)
        atomic_write_json(self.tracked_file, self.tracked)

    def _refresh_model_metrics(self):
        M.MODEL_INFO.clear()
        if self.registry.meta:
            M.MODEL_INFO.set(1, version=self.registry.version, family=self.registry.meta.get("family", ""))
            try:
                M.MODEL_TRAINED_THROUGH.set(parse_utc(self.registry.meta["trained_through"] + "T00:00:00Z"))
            except Exception:  # noqa: BLE001
                pass
        self.status["model_version"] = self.registry.version
        cf = self.registry.current_file
        self._current_mtime = cf.stat().st_mtime if cf.exists() else None

    def _maybe_reload(self):
        """Pick up a model promoted by another process (e.g. `make train`)."""
        cf = self.registry.current_file
        if cf.exists() and cf.stat().st_mtime != self._current_mtime:
            old = self.registry.version
            if self.registry.load_current() and self.registry.version != old:
                self.log("PROMOTE", "RELOADED", {"old_version": old, "new_version": self.registry.version,
                                                 "new_sha256": self.registry.meta["model_sha256"],
                                                 "serving_verified": True}, central=False)
            self._refresh_model_metrics()

    # ------------------------------------------------------------------ bootstrap
    def bootstrap(self):
        self.status["state"] = "BOOTSTRAPPING"
        if not self.history.bars:
            frame, rep, _ = load_csv(self.s.dataset_path)
            self.history.seed(frame)
            if rep.n_invalid_rows:
                M.VALIDATION_FAILURES.inc(rep.n_invalid_rows)
            self.log("VALIDATE", "OK" if rep.ok else "ISSUES",
                     {"source": str(self.s.dataset_path), "rows": rep.n_rows, "invalid_rows": rep.n_invalid_rows,
                      "first_date": rep.first_date, "last_date": rep.last_date, "issues": rep.issues[:20]},
                     central=False)
        if not self.registry.load_current():
            self.log("RETRAIN_REQUESTED", "BOOTSTRAP", {"reason": "no serving model"}, central=False)
            res = run_training(self.history.frame(), self.registry, trigger={"type": "bootstrap"},
                               data_version=dvc_revision(self.s.dataset_path),
                               mlflow_uri=self.s.mlflow_tracking_uri,
                               log=lambda a, o, d, mv: self.log(a, o, d, mv, central=False), bootstrap=True)
            if res["outcome"] != "promoted":
                self.log("ERROR", "BOOTSTRAP_FAILED", res, central=False)
        self._refresh_model_metrics()
        self.ready = self.registry.model is not None
        if not self.s.replay and self.registry.meta:
            d = check_drift(self.history.frame(), self.registry.meta["reference"], self.tracked)
            M.DRIFT.set(1 if d["detected"] else 0)
            self.status["drift_detected"] = d["detected"]
            self.log("DRIFT_CHECK", "DETECTED" if d["detected"] else "NOT_DETECTED", d, central=False)
            self.status["state"] = "IDLE_OFFLINE"

    # ------------------------------------------------------------------ main loops
    def run(self):
        M.AGENT_UP.set(1)
        try:
            self.bootstrap()
            if not self.s.replay:
                while not self.stop_event.wait(30):  # offline: serve API, never contact instructor
                    self._maybe_reload()
                return
            threading.Thread(target=self.evidence_loop, daemon=True, name="evidence").start()
            self.replay_loop()
        except Exception as e:  # noqa: BLE001
            self.status["state"] = "ERROR"
            self.log("ERROR", "AGENT_CRASH", {"error": str(e), "trace": traceback.format_exc()[-2000:]})
            raise
        finally:
            M.AGENT_UP.set(0)

    def replay_loop(self):
        poll = self.s.poll_seconds
        while not self.stop_event.is_set():
            self._maybe_reload()
            r = self.client.session()
            if r.status == 200 and r.body:
                sess = r.body
                poll = float(sess.get("poll_seconds") or self.s.poll_seconds)
                if sess.get("evidence_deadline_utc"):
                    self.evidence_deadline = parse_utc(sess["evidence_deadline_utc"])
                if self.s.session_id and sess.get("session_id") != self.s.session_id:
                    self.status["state"] = "CONFIG_ERROR"
                    self.log("ERROR", "SESSION_MISMATCH", {"expected": self.s.session_id,
                                                           "got": sess.get("session_id")}, central=False)
                else:
                    try:
                        if self.handle_session(sess) == "STOP":
                            return
                    except Exception as e:  # noqa: BLE001 - keep listening no matter what
                        self.status["state"] = "ERROR"
                        self.log("ERROR", "EVENT_HANDLER_EXCEPTION",
                                 {"error": str(e), "trace": traceback.format_exc()[-2000:]},
                                 event_id=(sess or {}).get("event_id"))
            elif r.status in (401, 403):
                self.status["state"] = "CONFIG_ERROR"
                self.log("ERROR", f"AUTH_{r.status}", {"error": r.error}, central=False)
                poll = max(poll, 15)
            elif r.status == 429 and r.retry_after:
                poll = max(poll, r.retry_after)
            else:
                self.log("ERROR", "SESSION_POLL_FAILED", {"http_status": r.status, "error": r.error}, central=False)
            self.stop_event.wait(poll)

    def handle_session(self, sess: dict):
        phase = sess.get("phase")
        eid = sess.get("event_id")
        if phase == "WAITING":
            if not self.ready:
                self.bootstrap()
            self.status["state"] = "WAITING"
            return None
        if phase == "OPEN" and eid:
            rec = self.store.get(sess["session_id"], eid)
            if rec and rec.get("receipt"):
                self.status["state"] = "SUBMITTED"
                return None  # repeated poll of an accepted event: no new decision
            if rec and rec.get("final_error"):
                return None  # contract/auth error already logged; never send a revision
            if rec:  # decided but not acknowledged (e.g. restart): identical retry
                self.submit(rec["payload"], sess)
                return None
            self.process_open(sess)
            return None
        if phase == "CLOSED":
            self.status["state"] = "CLOSED"
            if eid:
                rec = self.store.get(sess["session_id"], eid)
                if rec and not rec.get("receipt") and not rec.get("final_error"):
                    self.submit(rec["payload"], sess, recover_only=True)
            return None
        if phase == "FINISHED":
            self.finish(sess)
            return "STOP"
        return None

    # ------------------------------------------------------------------ one event
    def process_open(self, sess: dict):
        eid, sid, as_of = sess["event_id"], sess["session_id"], sess.get("as_of")
        self.status.update(state="PROCESSING", last_event_id=eid)
        t0 = time.perf_counter()
        r = self.client.bars(self.s.bars_limit)
        if r.status != 200 or not isinstance(r.body, dict):
            self.log("FETCH", "FAILED", {"http_status": r.status, "error": r.error}, event_id=eid, central=False)
            return  # re-poll; retries happen within the deadline via the loop
        body = r.body
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (sid, eid, as_of):
            self.log("FETCH", "EVENT_MISMATCH_DISCARDED",
                     {"session": [sid, eid, as_of],
                      "bars": [body.get("session_id"), body.get("event_id"), body.get("as_of")]},
                     event_id=eid, central=False)
            return
        bars = body.get("bars")
        snap_path = self.snap_dir / sid / f"{eid}.json"
        if not snap_path.exists():  # preserve the ORIGINAL received snapshot
            atomic_write_json(snap_path, body)
        data_sha = canonical_sha256(bars) if isinstance(bars, list) else None
        self.log("FETCH", "OK", {"rows": len(bars) if isinstance(bars, list) else None, "as_of": as_of,
                                 "snapshot": str(snap_path), "data_sha256": data_sha},
                 event_id=eid, central=False)
        payload = self.decide(sess, bars, data_sha)
        payload_rec = self.store.save_pending(payload)  # persist BEFORE sending
        payload = payload_rec["payload"]
        self.latest_payload = payload
        atomic_write_json(self.latest_file, payload)
        M.LATENCY.observe(time.perf_counter() - t0)
        M.LAST_EVENT_TS.set(time.time())
        self.submit(payload, sess)
        self.notifier.publish(payload)  # additive; async, never raises, no-op when disabled
        self.maybe_retrain(eid, as_of)

    def decide(self, sess: dict, bars, data_sha: str | None) -> dict:
        eid, as_of = sess["event_id"], sess.get("as_of")
        rep = validate_snapshot(bars if isinstance(bars, list) else [])
        if not isinstance(bars, list):
            rep.issues.append("bars missing")
        invalid = rep.n_invalid_rows > 0 or rep.out_of_order or not isinstance(bars, list)
        if invalid:
            M.VALIDATION_FAILURES.inc(max(rep.n_invalid_rows, 1))
        self.history.merge(rep)
        all_dates = sorted({b.get("date") for b in (bars or []) if isinstance(b, dict) and isinstance(b.get("date"), str)})
        window = set(all_dates[-POLICY.feature_lookback:])
        bad_in_window = sorted(window & rep.invalid_dates)
        self.log("VALIDATE", "FAILED" if invalid else "OK",
                 {"rows": rep.n_rows, "invalid_rows": rep.n_invalid_rows, "out_of_order": rep.out_of_order,
                  "invalid_in_feature_window": bad_in_window, "issues": rep.issues[:25],
                  "last_date": rep.last_date, "as_of": as_of},
                 event_id=eid, central=invalid)
        self.settle(as_of)
        frame = self.history.frame(through=as_of)
        # ---- drift check (always attempted, on validated data only)
        meta = self.registry.meta
        drift = check_drift(frame, meta["reference"], self.tracked) if meta else {"detected": False, "sufficient": False}
        detected = bool(drift.get("detected"))
        M.DRIFT.set(1 if detected else 0)
        for name, c in drift.get("components", {}).items():
            stat = c["statistic"]
            M.DRIFT_STAT.set(stat, component=name)
            thr = c["threshold"]
            M.DRIFT_THRESHOLD.set(thr[1] if isinstance(thr, list) else thr, component=name)
        self.status["drift_detected"] = detected
        drift_eid = self.log("DRIFT_CHECK", "DETECTED" if detected else
                             ("NOT_DETECTED" if drift.get("sufficient") else "INSUFFICIENT_DATA"),
                             drift, event_id=eid)
        # ---- new actionable alert -> automatic retrain request
        st = self.astate
        st["events_processed"] += 1
        st["events_since_alert"] += 1
        if detected and (not st["last_drift"] or st["events_since_alert"] >= POLICY.alert_cooldown_events):
            st["events_since_alert"] = 0
            st["pending_retrain"] = {"type": "drift", "evidence_id": drift_eid, "event_id": eid,
                                     "as_of": as_of, "statistic": drift.get("statistic"),
                                     "threshold": drift.get("threshold"),
                                     "components": [k for k, c in drift.get("components", {}).items() if c.get("detected")]}
            st["blocked_logged_for"] = None
            self.log("RETRAIN_REQUESTED", "QUEUED", st["pending_retrain"], event_id=eid)
        st["last_drift"] = detected
        self._save_state()
        # ---- decide predict vs abstain
        reason, prob = "OK", None
        if data_sha is None:
            reason = "INVALID_DATA"
        elif not isinstance(bars, list) or as_of not in rep.valid or rep.last_date != as_of or bad_in_window:
            reason = "INVALID_DATA"
        elif self.registry.model is None:
            reason = "MODEL_UNAVAILABLE"
        else:
            prob = predict_proba(self.registry.model, frame)
            if prob is None:
                reason = "INSUFFICIENT_DATA"
        meta = self.registry.meta
        payload = {
            "schema_version": SCHEMA_VERSION, "roll_no": self.s.roll_no, "session_id": sess["session_id"],
            "event_id": eid, "symbol": SYMBOL, "as_of": as_of, "target_date": sess.get("next_session"),
            "status": "PREDICTED" if reason == "OK" else "ABSTAINED",
            "direction": None if prob is None else ("UP" if prob > 0.5 else "DOWN"),
            "probability_up": None if prob is None else round(float(np.clip(prob, 0.0, 1.0)), 6),
            "model_version": meta["model_version"] if meta else None,
            "model_sha256": meta["model_sha256"] if meta else None,
            "trained_through": meta["trained_through"] if meta else None,
            "data_sha256": data_sha,
            "drift_detected": detected,
            "reason_code": reason,
        }
        if meta and meta["trained_through"] > (as_of or ""):
            # serving model is newer than the visible data (cannot happen with past-only training,
            # but never claim a future cutoff)
            payload.update(status="ABSTAINED", direction=None, probability_up=None, reason_code="MODEL_UNAVAILABLE")
            reason = "MODEL_UNAVAILABLE"
        if payload["status"] == "PREDICTED":
            M.LAST_PROB.set(payload["probability_up"])
            self.log("PREDICT", payload["direction"], {"probability_up": payload["probability_up"],
                                                       "target_date": payload["target_date"]}, event_id=eid,
                     central=False)
            self.tracked.append({"event_id": eid, "as_of": as_of, "target_date": payload["target_date"],
                                 "probability_up": payload["probability_up"], "outcome": None})
            self._save_state()
        else:
            self.log("ABSTAIN", reason, {"invalid_in_feature_window": bad_in_window,
                                         "as_of_valid": as_of in rep.valid}, event_id=eid)
        return payload

    # ------------------------------------------------------------------ labels
    def settle(self, through: str | None):
        """Mature outcomes: UP iff next valid close > this valid close (only when both visible)."""
        frame = self.history.frame(through=through)
        if frame.empty:
            return
        idx = {d: i for i, d in enumerate(frame["date"])}
        closes = frame["close"].values
        changed = False
        for t in self.tracked:
            if t["outcome"] is not None:
                continue
            i = idx.get(t["as_of"])
            if i is None or i + 1 >= len(frame):
                continue
            t["outcome"] = 1 if closes[i + 1] > closes[i] else 0
            t["label_date"] = frame["date"].iloc[i + 1]
            changed = True
        mat = [t for t in self.tracked if t["outcome"] is not None]
        if mat:
            p = np.array([t["probability_up"] for t in mat[-POLICY.perf_window:]])
            y = np.array([t["outcome"] for t in mat[-POLICY.perf_window:]])
            M.ROLLING_BRIER.set(float(np.mean((p - y) ** 2)))
            M.ROLLING_ACC.set(float(np.mean((p > 0.5) == y)))
            M.MATURED.set(len(mat))
        if changed:
            self._save_state()

    # ------------------------------------------------------------------ submission
    def submit(self, payload: dict, sess: dict, recover_only=False) -> bool:
        sid, eid = payload["session_id"], payload["event_id"]
        deadline = parse_utc(sess.get("deadline_utc")) or (self.now() + 60)
        attempt = len([1 for r in self.pred_log.read() if r.get("event_id") == eid and r.get("session_id") == sid])
        while not self.stop_event.is_set():
            attempt += 1
            r = self.client.post_prediction(payload)
            ok = r.status in (200, 201) and isinstance(r.body, dict) and r.body.get("receipt_id")
            self.pred_log.append({"timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": sid,
                                  "event_id": eid, "attempt_no": attempt, "payload": payload,
                                  "http_status": r.status, "receipt": r.body if ok else None,
                                  "error": None if ok else (r.error or str(r.body))[:500]})
            if ok:
                self.store.save_receipt(sid, eid, r.body)
                if r.status == 201 or not recover_only:
                    M.PREDICTIONS.inc(status=payload["status"])
                self.status.update(last_receipt_id=r.body["receipt_id"], state="SUBMITTED")
                self.log("SUBMIT", "ACCEPTED", {"http_status": r.status, "receipt_id": r.body["receipt_id"],
                                                "attempt_no": attempt}, event_id=eid, central=False)
                return True
            M.SUBMISSION_FAILURES.inc()
            if r.status in FATAL_HTTP:
                # 401/403 config, 422 contract, 409 closed/stale/conflict: log, no blind retry
                self.store.save_final_error(sid, eid, f"HTTP {r.status}: {r.error}")
                self.log("ERROR", f"SUBMIT_HTTP_{r.status}", {"error": r.error, "attempt_no": attempt},
                         event_id=eid)
                return False
            wait = r.retry_after if r.retry_after else min(0.5 * 2 ** (attempt - 1), 5.0)
            if recover_only or self.now() + wait > deadline:
                self.log("ERROR", "SUBMIT_DEADLINE", {"http_status": r.status, "error": r.error,
                                                      "attempt_no": attempt}, event_id=eid)
                return False
            self.sleep(wait)
        return False

    # ------------------------------------------------------------------ retraining
    def maybe_retrain(self, event_id: str, as_of: str):
        trig = self.astate.get("pending_retrain")
        if not trig or (self._retrain_thread and self._retrain_thread.is_alive()):
            return
        frame = self.history.frame(through=as_of)
        lab = labelled(build_features(frame))
        cutoff = (self.registry.meta or {}).get("trained_through", "")
        new_labels = int((lab["label_date"] > cutoff).sum()) if len(lab) else 0
        if len(lab) < POLICY.min_train_rows or new_labels < POLICY.min_new_labels_for_retrain:
            if self.astate.get("blocked_logged_for") != event_id:
                M.RETRAIN_BLOCKED.inc()
                self.astate["blocked_logged_for"] = event_id
                self._save_state()
                self.log("RETRAIN_REQUESTED", "BLOCKED_INSUFFICIENT_DATA",
                         {"trigger_evidence_id": trig.get("evidence_id"), "labelled_rows": int(len(lab)),
                          "new_labels_since_cutoff": new_labels, "incumbent_cutoff": cutoff,
                          "required_rows": POLICY.min_train_rows,
                          "required_new_labels": POLICY.min_new_labels_for_retrain,
                          "will_resume": "automatically when enough labels mature"}, event_id=trig.get("event_id"))
            return
        self.astate["pending_retrain"] = None
        self._save_state()
        trig_event = trig.get("event_id") or event_id
        data_version = f"replay:{self.session_id}:{as_of}"

        def work():
            self.log("RETRAIN_REQUESTED", "STARTED", {"trigger_evidence_id": trig.get("evidence_id"),
                                                      "data_version": data_version, "label_cutoff": str(lab["label_date"].iloc[-1]),
                                                      "labelled_rows": int(len(lab)), "new_labels": new_labels},
                     event_id=trig_event)
            res = run_training(frame, self.registry, trigger=trig, data_version=data_version,
                               mlflow_uri=self.s.mlflow_tracking_uri,
                               log=lambda a, o, d, mv: self.log(a, o, d, mv, event_id=trig_event))
            self._refresh_model_metrics()
            if res["outcome"] == "failed":
                self.log("ERROR", "RETRAIN_FAILED", {"error": res.get("error")}, event_id=trig_event)

        self._retrain_thread = threading.Thread(target=work, daemon=True, name="retrain")
        self._retrain_thread.start()

    # ------------------------------------------------------------------ finish + evidence
    def finish(self, sess: dict):
        r = self.client.bars(self.s.bars_limit)
        if r.status == 200 and isinstance(r.body, dict) and isinstance(r.body.get("bars"), list):
            rep = validate_snapshot(r.body["bars"])
            self.history.merge(rep)
            atomic_write_json(self.snap_dir / sess["session_id"] / "FINISHED.json", r.body)
            self.settle(sess.get("as_of"))
        mat = [t for t in self.tracked if t["outcome"] is not None]
        summary = {"predictions_tracked": len(self.tracked), "matured": len(mat)}
        if mat:
            p = np.array([t["probability_up"] for t in mat])
            y = np.array([t["outcome"] for t in mat])
            summary.update(brier=float(np.mean((p - y) ** 2)), accuracy=float(np.mean((p > 0.5) == y)))
        self.log("VALIDATE", "SESSION_FINISHED", summary, central=False)
        if self._retrain_thread and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=300)
        self.status["state"] = "FINISHED"

    def evidence_loop(self):
        while True:
            if self.evidence_deadline and self.now() > self.evidence_deadline + 5:
                return
            self.deliver_evidence_once()
            M.EVIDENCE_PENDING.set(len(self.outbox.list_pending()))
            if self.stop_event.wait(2):
                self.deliver_evidence_once()
                return

    def deliver_evidence_once(self):
        for path in self.outbox.list_pending():
            env = json.loads(path.read_text())
            r = self.client.post_evidence(env)
            ok = r.status in (200, 201)
            self.receipt_log.append({"timestamp_utc": utcnow(), "payload": env, "http_status": r.status,
                                     "receipt": r.body if ok else None,
                                     "error": None if ok else (r.error or str(r.body))[:500]})
            if ok:
                self.outbox.mark(path, True)
            elif r.status in FATAL_HTTP:
                M.EVIDENCE_FAILURES.inc()
                self.outbox.mark(path, False)
            else:
                M.EVIDENCE_FAILURES.inc()
                if r.status in TRANSIENT and r.retry_after:
                    self.sleep(min(r.retry_after, 10))
                break  # transient: retry later, keep order
