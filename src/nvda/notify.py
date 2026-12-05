"""Optional "Get notified" feature: customers register a webhook URL and receive each new prediction.

Additive and OFF by default:
  * Enabled only when NOTIFY_ENABLED=true. When off, the /notify endpoints answer 404 and the agent
    never calls out, so behaviour is byte-for-byte the same as before.
  * Delivery happens on a background worker thread with a short timeout. A slow or broken customer
    webhook can never delay, change or block the graded prediction submission.
  * Only a public subset of the prediction is sent (no tokens, no hashes of private data).
  * Safety: https only (http allowed only when NOTIFY_ALLOW_PRIVATE=true, for local testing),
    loopback/private/link-local targets rejected (SSRF guard), at most MAX_SUBSCRIBERS URLs,
    each (url, event_id) delivered at most once (duplicates and restarts do not re-send).
"""
from __future__ import annotations

import ipaddress
import json
import os
import queue
import socket
import threading
from pathlib import Path
from urllib.parse import urlparse

from . import metrics as M

MAX_SUBSCRIBERS = 50
TIMEOUT_S = 3.0
PUBLIC_FIELDS = ("roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
                 "direction", "probability_up", "model_version", "trained_through", "drift_detected",
                 "reason_code")

NOTIFICATIONS = M.Counter("nvda_notifications_total", "Customer webhook notifications by outcome",
                          [{"outcome": "sent"}, {"outcome": "failed"}])
SUBSCRIBERS = M.Gauge("nvda_notify_subscribers", "Registered customer webhooks")


def env_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("NOTIFY_ENABLED", "false")).strip().lower() in ("1", "true", "yes", "on")


def _default_resolver(host: str) -> list[str]:
    return [ai[4][0] for ai in socket.getaddrinfo(host, None)]


class Notifier:
    def __init__(self, state_dir: Path, enabled: bool = False, http=None, resolver=None,
                 allow_private: bool = False, sync: bool = False):
        self.enabled = enabled
        self.path = Path(state_dir) / "notify_subscribers.json"
        self.sent_path = Path(state_dir) / "notify_sent.json"
        self.allow_private = allow_private
        self.resolver = resolver or _default_resolver
        self.sync = sync
        if http is None:
            import requests
            http = requests
        self.http = http
        self._lock = threading.Lock()
        self.subs: list[str] = self._load(self.path, [])
        self.sent: set[str] = set(self._load(self.sent_path, []))
        SUBSCRIBERS.set(len(self.subs))
        self._q: queue.Queue = queue.Queue()
        if enabled and not sync:
            threading.Thread(target=self._worker, daemon=True, name="notify").start()

    @classmethod
    def from_env(cls, state_dir: Path, env=None) -> "Notifier":
        env = os.environ if env is None else env
        allow = str(env.get("NOTIFY_ALLOW_PRIVATE", "false")).lower() in ("1", "true", "yes")
        return cls(state_dir, enabled=env_enabled(env), allow_private=allow)

    # ---------------------------------------------------------------- persistence
    @staticmethod
    def _load(p: Path, default):
        try:
            return json.loads(p.read_text())
        except Exception:
            return default

    def _save(self, p: Path, obj):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj))
        os.replace(tmp, p)

    # ---------------------------------------------------------------- validation
    def validate_url(self, url) -> str | None:
        """Return an error message, or None if the URL is acceptable."""
        if not isinstance(url, str) or len(url) > 2048:
            return "url must be a string up to 2048 characters"
        u = urlparse(url.strip())
        allowed = ("https", "http") if self.allow_private else ("https",)
        if u.scheme not in allowed or not u.hostname:
            return "url must be an absolute https:// URL"
        if u.username or u.password:
            return "credentials in the URL are not allowed"
        if self.allow_private:
            return None
        try:
            addrs = self.resolver(u.hostname)
        except Exception:
            return "host could not be resolved"
        for a in addrs:
            ip = ipaddress.ip_address(a)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast \
                    or ip.is_unspecified:
                return "private, loopback or internal addresses are not allowed"
        return None

    # ---------------------------------------------------------------- subscriptions
    def subscribe(self, url) -> tuple[bool, str]:
        err = self.validate_url(url)
        if err:
            return False, err
        url = url.strip()
        with self._lock:
            if url in self.subs:
                return True, "already subscribed"
            if len(self.subs) >= MAX_SUBSCRIBERS:
                return False, "subscriber limit reached"
            self.subs.append(url)
            self._save(self.path, self.subs)
            SUBSCRIBERS.set(len(self.subs))
        return True, "subscribed"

    def unsubscribe(self, url) -> bool:
        with self._lock:
            if url not in self.subs:
                return False
            self.subs.remove(url)
            self._save(self.path, self.subs)
            SUBSCRIBERS.set(len(self.subs))
        return True

    # ---------------------------------------------------------------- delivery
    def message(self, payload: dict) -> dict:
        return {"type": "nvda.prediction"} | {k: payload.get(k) for k in PUBLIC_FIELDS}

    def publish(self, payload: dict):
        """Called by the agent AFTER the prediction is persisted. Never raises."""
        if not self.enabled or not payload or not self.subs:
            return
        try:
            msg = self.message(payload)
            for url in list(self.subs):
                key = f"{url}|{payload.get('session_id')}|{payload.get('event_id')}"
                if key in self.sent:
                    continue
                if self.sync:
                    self._deliver(url, key, msg)
                else:
                    self._q.put((url, key, msg))
        except Exception:
            NOTIFICATIONS.inc(outcome="failed")

    def _deliver(self, url, key, msg):
        try:
            r = self.http.post(url, json=msg, timeout=TIMEOUT_S, allow_redirects=False)
            ok = 200 <= int(getattr(r, "status_code", 0)) < 300
        except Exception:
            ok = False
        NOTIFICATIONS.inc(outcome="sent" if ok else "failed")
        if ok:
            with self._lock:
                self.sent.add(key)
                self._save(self.sent_path, sorted(self.sent)[-5000:])

    def _worker(self):
        while True:
            url, key, msg = self._q.get()
            self._deliver(url, key, msg)


POPUP_HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NVDA - Get notified</title>
<style>body{font-family:system-ui,sans-serif;margin:40px;color:#1d2127}
button{padding:9px 16px;border:0;border-radius:6px;background:#0b57d0;color:#fff;cursor:pointer}
.bg{display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);align-items:center;justify-content:center}
.box{background:#fff;padding:22px;border-radius:10px;width:min(440px,90vw)}
input{width:100%;padding:9px;margin:10px 0;box-sizing:border-box}#msg{margin-top:10px}</style></head><body>
<h1>NVDA Market Intelligence</h1><p>Receive every new prediction at your own webhook.</p>
<button onclick="document.getElementById('bg').style.display='flex'">Get notified</button>
<div class="bg" id="bg" role="dialog" aria-modal="true" aria-labelledby="t"><div class="box">
<h2 id="t" style="margin-top:0">Get notified</h2>
<p>Enter an https webhook URL. Each new prediction is POSTed there as JSON.</p>
<input id="url" type="url" placeholder="https://example.com/my-webhook">
<button onclick="sub('subscribe')">Subscribe</button> <button onclick="sub('unsubscribe')">Unsubscribe</button>
<button onclick="document.getElementById('bg').style.display='none'" style="background:#666">Close</button>
<div id="msg"></div></div></div>
<script>async function sub(a){const m=document.getElementById('msg');
try{const r=await fetch('/notify/'+a,{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({url:document.getElementById('url').value})});const j=await r.json();
m.textContent=(r.ok?'OK: ':'Error: ')+(j.message||j.error_code);}catch(e){m.textContent='Error: '+e}}</script>
</body></html>"""
