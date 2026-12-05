"""Student-built mock of the instructor API contract (v1 + v2 agent-events). DEVELOPMENT ONLY.

Timeline: WAITING (warm-up) -> for each event: OPEN (open_s) -> CLOSED (gap_s) -> ... -> FINISHED.
Synthetic bars continue after the dev CSV. Scenario injections (default scenario):
  * event BAD_AT: latest bar has close=null (malformed) ; next event repairs it
  * event DUP_AT: a conflicting duplicate of an older date
  * events >= SHIFT_AT: volatility x4 and volume x3 (genuine regime shift -> drift)
  * MOCK_FLAKY=1: first POST of each prediction returns 503 with Retry-After: 1
Run: python -m nvda.mock_server  (port 9000)
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from .data import load_csv

PRED_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
             "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
             "drift_detected", "reason_code"}
EVID_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
             "outcome", "model_version", "details"}


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MockMarket:
    def __init__(self, dataset, token="dev-token", session_id="mock-01", n_events=10, open_s=20.0, gap_s=4.0,
                 warmup_s=10.0, poll=2, bad_at=3, dup_at=7, shift_at=5, flaky=False, seed=7, clock=time.time):
        hist, _, _ = load_csv(dataset)
        self.hist = hist.to_dict("records")
        self.token, self.session_id, self.n = token, session_id, n_events
        self.open_s, self.gap_s, self.warmup_s, self.poll = open_s, gap_s, warmup_s, poll
        self.bad_at, self.dup_at, self.shift_at, self.flaky = bad_at, dup_at, shift_at, flaky
        self.clock = clock
        self.t0 = clock()
        self.synth = self._synthesize(seed)
        self.preds: dict = {}
        self.evidence: dict = {}
        self.attempts: dict = {}
        self.lock = threading.Lock()

    def _synthesize(self, seed):
        rng = np.random.default_rng(seed)
        last = self.hist[-1]
        closes = np.array([b["close"] for b in self.hist])
        sigma = float(np.std(np.diff(np.log(closes[-250:]))))
        vol = float(np.median([b["volume"] for b in self.hist[-60:]]))
        dates = pd.bdate_range(pd.Timestamp(last["date"]) + pd.Timedelta(days=1), periods=self.n + 1)
        out, c = [], last["close"]
        for k, d in enumerate(dates, start=1):
            shifted = self.shift_at is not None and k >= self.shift_at
            s = sigma * (4 if shifted else 1)
            o = c * float(np.exp(rng.normal(0, s / 3)))
            c = c * float(np.exp(rng.normal(0, s)))
            hi, lo = max(o, c) * (1 + abs(rng.normal(0, s / 2))), min(o, c) * (1 - abs(rng.normal(0, s / 2)))
            v = int(vol * (3 if shifted else 1) * float(np.exp(rng.normal(0, 0.3))))
            out.append({"date": d.strftime("%Y-%m-%d"), "open": round(o, 4), "high": round(hi, 4),
                        "low": round(lo, 4), "close": round(c, 4), "volume": v})
        return out

    # ---------------------------------------------------------------- timeline
    def state(self):
        t = self.clock() - self.t0
        if t < self.warmup_s:
            return {"phase": "WAITING", "k": 0}
        t -= self.warmup_s
        cycle = self.open_s + self.gap_s
        k = int(t // cycle) + 1
        if k > self.n:
            return {"phase": "FINISHED", "k": self.n + 1}
        within = t - (k - 1) * cycle
        start = self.t0 + self.warmup_s + (k - 1) * cycle
        return {"phase": "OPEN" if within < self.open_s else "CLOSED", "k": k,
                "deadline": start + self.open_s}

    def visible(self, k):
        """Bars visible at event k (k synthetic bars released)."""
        bars = copy.deepcopy(self.hist + self.synth[:k])
        if k == self.bad_at:
            bars[-1]["close"] = None
        if k == self.dup_at and len(bars) > 5:
            dup = dict(bars[-4])
            dup["close"] = round(dup["close"] * 1.1, 4)
            bars.insert(len(bars) - 3, dup)
        return bars

    def session(self):
        st = self.state()
        k, ph = st["k"], st["phase"]
        base = {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": ph,
                "poll_seconds": self.poll, "evidence_deadline_utc": iso(self.t0 + self.warmup_s +
                                                                         self.n * (self.open_s + self.gap_s) + 600)}
        if ph == "WAITING":
            return {**base, "as_of": None, "next_session": None, "event_id": None, "deadline_utc": None}
        if ph == "FINISHED":
            return {**base, "as_of": self.synth[self.n]["date"] if self.n < len(self.synth) else None,
                    "next_session": None, "event_id": None, "deadline_utc": None}
        return {**base, "as_of": self.synth[k - 1]["date"], "next_session": self.synth[k]["date"],
                "event_id": f"evt-{k:04d}", "deadline_utc": iso(st["deadline"])}


def create_mock_app(m: MockMarket) -> Flask:
    app = Flask("mock")

    def auth():
        if request.headers.get("Authorization") != f"Bearer {m.token}":
            return jsonify(error_code="UNAUTHORIZED", message="invalid credentials"), 401
        return None

    @app.get("/v1/session")
    def session():
        return auth() or jsonify(m.session())

    @app.get("/v1/bars")
    def bars():
        if (a := auth()):
            return a
        limit = int(request.args.get("limit", 750))
        if not 1 <= limit <= 1500:
            return jsonify(error_code="INVALID", message="limit"), 422
        st, s = m.state(), m.session()
        if st["phase"] == "WAITING":
            return jsonify(session_id=m.session_id, event_id=None, as_of=None, bars=m.hist[-limit:])
        k = min(st["k"], m.n + 1) if st["phase"] == "FINISHED" else st["k"]
        rows = m.visible(k if st["phase"] != "FINISHED" else m.n + 1)[-limit:]
        return jsonify(session_id=m.session_id, event_id=s["event_id"], as_of=s["as_of"] or rows[-1]["date"],
                       bars=rows)

    @app.post("/v1/predictions")
    def predictions():
        if (a := auth()):
            return a
        p = request.get_json(silent=True)
        if not isinstance(p, dict) or set(p) != PRED_KEYS or p.get("schema_version") != "1.0":
            return jsonify(error_code="INVALID_PAYLOAD", message="schema"), 422
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not isinstance(pu, (int, float)) or not 0 <= pu <= 1 or p["direction"] != ("UP" if pu > 0.5 else "DOWN"):
                return jsonify(error_code="INVALID_PAYLOAD", message="probability/direction"), 422
        if p["session_id"] != m.session_id:
            return jsonify(error_code="IDENTITY", message="session mismatch"), 403
        key = (p["session_id"], p["roll_no"], p["event_id"])
        with m.lock:
            if key in m.preds:
                prev = m.preds[key]
                if prev["payload"] == p:
                    return jsonify(prev["receipt"]), 200
                return jsonify(error_code="CONFLICT", message="conflicting duplicate"), 409
            st, s = m.state(), m.session()
            if st["phase"] != "OPEN" or s["event_id"] != p["event_id"]:
                return jsonify(error_code="STALE", message="event closed or stale"), 409
            m.attempts[key] = m.attempts.get(key, 0) + 1
            if m.flaky and m.attempts[key] == 1:
                r = jsonify(error_code="UNAVAILABLE", message="try again")
                r.headers["Retry-After"] = "1"
                return r, 503
            rec = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(m.clock()), "status": "ACCEPTED"}
            m.preds[key] = {"payload": p, "receipt": rec}
            return jsonify(rec), 201

    @app.post("/v1/agent-events")
    def agent_events():
        if (a := auth()):
            return a
        raw = request.get_data()
        if len(raw) > 64 * 1024:
            return jsonify(error_code="TOO_LARGE", message="64KiB"), 413
        e = json.loads(raw or b"null")
        if not isinstance(e, dict) or set(e) != EVID_KEYS or not isinstance(e.get("details"), dict) \
                or not e.get("evidence_id") or len(e["evidence_id"]) > 128 or not e.get("outcome"):
            return jsonify(error_code="INVALID_PAYLOAD", message="schema"), 422
        key = (e["session_id"], e["roll_no"], e["evidence_id"])
        with m.lock:
            if key in m.evidence:
                if m.evidence[key]["payload"] == e:
                    return jsonify(m.evidence[key]["receipt"]), 200
                return jsonify(error_code="CONFLICT", message="evidence_id reuse"), 409
            rec = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(m.clock()), "status": "ACCEPTED"}
            m.evidence[key] = {"payload": e, "receipt": rec}
            return jsonify(rec), 201

    @app.get("/mock/state")
    def mock_state():
        return jsonify(session=m.session(), predictions=[v["payload"] for v in m.preds.values()],
                       evidence_count=len(m.evidence),
                       evidence_actions=sorted({v["payload"]["action"] for v in m.evidence.values()}))

    return app


def main():
    e = os.environ
    m = MockMarket(e.get("MOCK_DATASET", "/data/nvda.csv"), token=e.get("MOCK_TOKEN", "dev-token"),
                   session_id=e.get("MOCK_SESSION_ID", "mock-01"), n_events=int(e.get("MOCK_EVENTS", 10)),
                   open_s=float(e.get("MOCK_OPEN_SECONDS", 20)), gap_s=float(e.get("MOCK_GAP_SECONDS", 4)),
                   warmup_s=float(e.get("MOCK_WARMUP_SECONDS", 15)), poll=int(e.get("MOCK_POLL", 2)),
                   flaky=e.get("MOCK_FLAKY", "1") == "1")
    create_mock_app(m).run(host="0.0.0.0", port=int(e.get("MOCK_PORT", 9000)), threaded=True)


if __name__ == "__main__":
    main()
