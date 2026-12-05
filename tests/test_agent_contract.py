"""Prediction contract, idempotence/duplicates, abstention, restart and drift->retrain,
exercised against the student mock of the instructor API (in-process, no network)."""
import json

import pytest

from nvda.agent import Agent
from nvda.client import MarketClient
from nvda.config import load_settings
from nvda.mock_server import MockMarket, PRED_KEYS, create_mock_app


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class FlaskHttp:
    """requests-like adapter over a Flask test client."""

    class R:
        def __init__(self, resp):
            self.status_code, self.headers, self._r = resp.status_code, resp.headers, resp

        def json(self):
            return self._r.get_json()

    def __init__(self, app):
        self.c = app.test_client()

    def get(self, url, headers=None, params=None, timeout=None):
        return self.R(self.c.get("/" + url.split("://", 1)[1].split("/", 1)[1], headers=headers,
                                 query_string=params))

    def post(self, url, headers=None, json=None, timeout=None):
        return self.R(self.c.post("/" + url.split("://", 1)[1].split("/", 1)[1], headers=headers, json=json))


@pytest.fixture
def env(tmp_path, csv_path):
    clock = Clock()
    mock = MockMarket(csv_path, n_events=12, open_s=60, gap_s=10, warmup_s=5, bad_at=3, dup_at=None,
                      shift_at=5, flaky=True, clock=clock)
    app = create_mock_app(mock)
    s = load_settings({"ROLL_NO": "23I-6076", "DATA_MODE": "replay", "DATASET_PATH": str(csv_path),
                       "MARKET_API_URL": "http://mock", "MARKET_API_TOKEN": "dev-token", "SESSION_ID": "mock-01",
                       "EVIDENCE_PATH": str(tmp_path / "ev")})

    def make_agent():
        client = MarketClient(s.market_api_url, s.market_api_token, http=FlaskHttp(app))
        return Agent(s, client=client, sleep=lambda x: setattr(clock, "t", clock.t + x), now=clock)

    return {"clock": clock, "mock": mock, "settings": s, "make_agent": make_agent}


def goto_event(env, k, offset=1.0):
    m = env["mock"]
    env["clock"].t = m.t0 + m.warmup_s + (k - 1) * (m.open_s + m.gap_s) + offset


def poll(agent):
    r = agent.client.session()
    agent.session_id = r.body["session_id"]
    return agent.handle_session(r.body)


def test_waiting_then_prediction_contract(env):
    a = env["make_agent"]()
    poll(a)  # WAITING
    assert a.status["state"] == "WAITING" and a.registry.version == "nvda-v1"
    goto_event(env, 1)
    poll(a)
    rec = a.store.get("mock-01", "evt-0001")
    p = rec["payload"]
    assert set(p) == PRED_KEYS and rec["receipt"]["status"] == "ACCEPTED"
    assert p["status"] == "PREDICTED" and 0 <= p["probability_up"] <= 1
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert p["roll_no"] == "23I-6076" and p["trained_through"] <= p["as_of"] < p["target_date"]
    assert len(p["model_sha256"]) == 64 and len(p["data_sha256"]) == 64
    # flaky mock: first attempt 503 then identical retry accepted -> 2 attempt records, same payload
    attempts = [r for r in a.pred_log.read() if r["event_id"] == "evt-0001"]
    assert [r["http_status"] for r in attempts] == [503, 201]
    assert attempts[0]["payload"] == attempts[1]["payload"]
    assert "dev-token" not in (a.s.evidence_path / "predictions.jsonl").read_text()


def test_repeated_poll_is_not_new_day_and_restart_keeps_decision(env):
    a = env["make_agent"]()
    poll(a)
    goto_event(env, 1)
    poll(a)
    n = len(a.pred_log.read())
    poll(a)
    poll(a)
    assert len(a.pred_log.read()) == n  # no new decision / submission
    b = env["make_agent"]()  # simulated restart, same evidence volume
    b.bootstrap()
    poll(b)
    assert len(b.pred_log.read()) == n
    assert b.store.get("mock-01", "evt-0001")["receipt"] == a.store.get("mock-01", "evt-0001")["receipt"]


def test_conflicting_duplicate_rejected_by_server(env):
    a = env["make_agent"]()
    poll(a)
    goto_event(env, 1)
    poll(a)
    p = dict(a.store.get("mock-01", "evt-0001")["payload"])
    same = a.client.post_prediction(p)
    assert same.status == 200  # identical retry returns original receipt
    p["probability_up"] = 0.01
    p["direction"] = "DOWN"
    assert a.client.post_prediction(p).status == 409


def test_malformed_latest_bar_abstains_then_recovers(env):
    a = env["make_agent"]()
    poll(a)
    for k in (1, 2, 3, 4):
        goto_event(env, k)
        poll(a)
    p3 = a.store.get("mock-01", "evt-0003")["payload"]
    assert p3["status"] == "ABSTAINED" and p3["reason_code"] == "INVALID_DATA"
    assert p3["direction"] is None and p3["probability_up"] is None and isinstance(p3["drift_detected"], bool)
    assert a.store.get("mock-01", "evt-0003")["receipt"]  # abstention also submitted
    # original malformed snapshot preserved
    snap = json.loads((a.snap_dir / "mock-01" / "evt-0003.json").read_text())
    assert snap["bars"][-1]["close"] is None
    p4 = a.store.get("mock-01", "evt-0004")["payload"]
    assert p4["status"] == "PREDICTED"


def test_drift_triggers_retrain_with_evidence(env):
    a = env["make_agent"]()
    poll(a)
    for k in range(1, 13):
        goto_event(env, k)
        poll(a)
        if a._retrain_thread:
            a._retrain_thread.join(timeout=60)
    acts = [(e["action"], e["outcome"]) for e in a.agent_log.read()]
    assert ("DRIFT_CHECK", "DETECTED") in acts
    assert any(x == "RETRAIN_REQUESTED" for x, _ in acts)
    assert any(x == "QUALITY_CHECK" for x, _ in acts)
    assert any(x in ("PROMOTE", "REJECT") for x, _ in acts)
    # central evidence delivered with required keys
    a.deliver_evidence_once()
    rec = a.receipt_log.read()
    assert rec and all(r["http_status"] in (200, 201) for r in rec)
    assert {"DRIFT_CHECK", "QUALITY_CHECK"} <= {e["payload"]["action"] for e in env["mock"].evidence.values()}


def test_replay_requires_credentials():
    s = load_settings({"ROLL_NO": "23I-6076", "DATA_MODE": "replay"})
    errs = s.validate()
    assert any("MARKET_API_TOKEN" in e for e in errs) and any("SESSION_ID" in e for e in errs)
    assert load_settings({"ROLL_NO": "0123", "DATA_MODE": "offline"}).validate() == []
    assert load_settings({"ROLL_NO": "0123"}).roll_no == "0123"  # leading zeros preserved
