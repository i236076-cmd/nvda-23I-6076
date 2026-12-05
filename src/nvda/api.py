"""Student-hosted REST API (port 8000)."""
from __future__ import annotations

from flask import Flask, Response, jsonify, request

from . import metrics as M
from .notify import POPUP_HTML


def create_app(agent) -> Flask:
    app = Flask("nvda")

    @app.get("/health")
    def health():
        return jsonify(status="ok", roll_no=agent.s.roll_no)

    @app.get("/ready")
    def ready():
        ok = bool(agent.ready and agent.registry.model is not None)
        return jsonify(ready=ok, model_version=agent.registry.version), (200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        if not agent.latest_payload:
            return jsonify(error_code="NOT_FOUND", message="no prediction attempted yet"), 404
        return jsonify(agent.latest_payload)

    @app.get("/metrics")
    def metrics():
        return Response(M.render_all(), mimetype="text/plain; version=0.0.4")

    @app.get("/agent/status")
    def status():
        s = agent.status
        return jsonify({k: s.get(k) for k in ("roll_no", "last_event_id", "state", "last_action",
                                               "model_version", "drift_detected", "last_receipt_id")}
                       | {"mode": agent.s.data_mode, "pending_retrain": bool(agent.astate.get("pending_retrain"))})

    @app.get("/model")
    def model():
        m = agent.registry.meta or {}
        return jsonify({k: v for k, v in m.items() if k != "reference"})

    # ---------------------------------------------------------------- optional "Get notified"
    def _notifier():
        n = getattr(agent, "notifier", None)
        return n if (n is not None and n.enabled) else None

    def _disabled():
        return jsonify(error_code="DISABLED", message="notifications are not enabled"), 404

    @app.get("/notify")
    def notify_page():
        if not _notifier():
            return _disabled()
        return Response(POPUP_HTML, mimetype="text/html")

    @app.post("/notify/subscribe")
    def notify_subscribe():
        n = _notifier()
        if not n:
            return _disabled()
        body = request.get_json(silent=True) or {}
        ok, msg = n.subscribe(body.get("url"))
        return jsonify(ok=ok, message=msg), (200 if ok else 400)

    @app.post("/notify/unsubscribe")
    def notify_unsubscribe():
        n = _notifier()
        if not n:
            return _disabled()
        body = request.get_json(silent=True) or {}
        removed = n.unsubscribe(body.get("url"))
        return jsonify(ok=removed, message="unsubscribed" if removed else "not subscribed"), (200 if removed else 404)

    @app.get("/notify/status")
    def notify_status():
        n = _notifier()
        if not n:
            return _disabled()
        return jsonify(enabled=True, subscribers=len(n.subs))  # never echo customer URLs

    return app
