"""Optional "Get notified" webhook feature: off by default, additive, safe."""
from test_agent_contract import env, goto_event, poll  # noqa: F401  (reuse mock fixture)

from nvda.api import create_app
from nvda.mock_server import PRED_KEYS
from nvda.notify import Notifier, env_enabled


class FakeHttp:
    def __init__(self, status=200, boom=False):
        self.calls, self.status, self.boom = [], status, boom

    def post(self, url, json=None, timeout=None, allow_redirects=None):
        if self.boom:
            raise ConnectionError("customer webhook down")
        self.calls.append((url, json))

        class R:
            status_code = self.status
        return R()


PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731


def make(tmp_path, **kw):
    kw.setdefault("http", FakeHttp())
    return Notifier(tmp_path, enabled=True, resolver=PUBLIC, sync=True, **kw)


def test_disabled_by_default(env, tmp_path):  # noqa: F811
    assert env_enabled({}) is False and env_enabled({"NOTIFY_ENABLED": "true"}) is True
    a = env["make_agent"]()
    assert a.notifier.enabled is False
    c = create_app(a).test_client()
    assert c.get("/notify").status_code == 404
    assert c.post("/notify/subscribe", json={"url": "https://example.com/h"}).status_code == 404
    # existing endpoints untouched
    assert c.get("/health").status_code == 200


def test_url_validation_blocks_unsafe_targets(tmp_path):
    n = make(tmp_path)
    assert n.subscribe("https://example.com/hook") == (True, "subscribed")
    assert n.subscribe("https://example.com/hook") == (True, "already subscribed")
    assert n.subscribe("http://example.com/hook")[0] is False          # https only
    assert n.subscribe("ftp://example.com")[0] is False
    assert n.subscribe("https://user:pw@example.com/h")[0] is False    # no credentials
    assert n.subscribe(None)[0] is False
    for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.2", "169.254.169.254", "::1"):
        bad = Notifier(tmp_path / ip, enabled=True, resolver=lambda h, ip=ip: [ip], sync=True, http=FakeHttp())
        ok, msg = bad.subscribe("https://internal.example/h")
        assert ok is False and "not allowed" in msg
    assert n.unsubscribe("https://example.com/hook") is True and n.subs == []


def test_publish_sends_public_fields_once_and_survives_failures(tmp_path):
    http = FakeHttp()
    n = make(tmp_path, http=http)
    n.subscribe("https://example.com/a")
    p = {k: None for k in PRED_KEYS} | {"session_id": "s1", "event_id": "evt-0001", "status": "PREDICTED",
                                        "probability_up": 0.57, "direction": "UP",
                                        "model_sha256": "x" * 64, "data_sha256": "y" * 64}
    n.publish(p)
    n.publish(p)  # duplicate event -> not re-sent
    assert len(http.calls) == 1
    msg = http.calls[0][1]
    assert msg["type"] == "nvda.prediction" and msg["event_id"] == "evt-0001" and msg["probability_up"] == 0.57
    assert "model_sha256" not in msg and "data_sha256" not in msg
    # restart keeps subscribers and the sent-ledger
    n2 = make(tmp_path, http=http)
    assert n2.subs == ["https://example.com/a"]
    n2.publish(p)
    assert len(http.calls) == 1
    # a broken customer webhook never raises
    bad = make(tmp_path / "b", http=FakeHttp(boom=True))
    bad.subscribe("https://example.com/b")
    bad.publish(p | {"event_id": "evt-0002"})  # no exception
    # disabled notifier is a no-op
    off = Notifier(tmp_path / "off", enabled=False, http=http, resolver=PUBLIC, sync=True)
    off.subs = ["https://example.com/a"]
    off.publish(p | {"event_id": "evt-0003"})
    assert len(http.calls) == 1


def test_enabled_end_to_end_does_not_change_submissions(env, tmp_path):  # noqa: F811
    a = env["make_agent"]()
    http = FakeHttp()
    a.notifier = Notifier(a.state_dir, enabled=True, http=http, resolver=PUBLIC, sync=True)
    c = create_app(a).test_client()
    assert c.get("/notify").status_code == 200 and b"Get notified" in c.get("/notify").data
    r = c.post("/notify/subscribe", json={"url": "https://customer.example/hook"})
    assert r.status_code == 200
    assert c.post("/notify/subscribe", json={"url": "http://127.0.0.1/x"}).status_code == 400
    assert c.get("/notify/status").get_json() == {"enabled": True, "subscribers": 1}
    poll(a)
    for k in (1, 2, 3):
        goto_event(env, k)
        poll(a)
    sent = [m for _, m in http.calls]
    assert [m["event_id"] for m in sent] == ["evt-0001", "evt-0002", "evt-0003"]
    for m in sent:
        rec = a.store.get("mock-01", m["event_id"])
        assert rec["receipt"]  # graded submission still accepted
        assert set(rec["payload"]) == PRED_KEYS  # contract unchanged
        assert m["status"] == rec["payload"]["status"] and m["probability_up"] == rec["payload"]["probability_up"]
