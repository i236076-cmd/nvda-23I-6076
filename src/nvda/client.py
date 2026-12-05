"""Instructor market API client. Bearer token on every request; never logged."""
from __future__ import annotations

from dataclasses import dataclass

import requests

TRANSIENT = {429, 500, 502, 503, 504}


@dataclass
class Response:
    status: int | None           # None = transport error
    body: dict | None
    retry_after: float | None = None
    error: str | None = None


class MarketClient:
    def __init__(self, base_url: str, token: str, http=None, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.token = token
        self.http = http or requests.Session()
        self.timeout = timeout

    def _headers(self, post=False):
        h = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        if post:
            h["Content-Type"] = "application/json"
        return h

    def _call(self, method: str, path: str, payload=None, params=None) -> Response:
        url = f"{self.base}{path}"
        try:
            if method == "GET":
                r = self.http.get(url, headers=self._headers(), params=params, timeout=self.timeout)
            else:
                r = self.http.post(url, headers=self._headers(True), json=payload, timeout=self.timeout)
        except Exception as e:  # noqa: BLE001 - transport errors are retried by callers
            return Response(None, None, error=f"transport: {type(e).__name__}: {e}"[:300])
        try:
            body = r.json()
        except Exception:  # noqa: BLE001
            body = None
        ra = None
        if r.headers.get("Retry-After"):
            try:
                ra = float(r.headers["Retry-After"])
            except ValueError:
                ra = None
        err = None if r.status_code < 400 else (body or {}).get("message", f"HTTP {r.status_code}")
        return Response(r.status_code, body, ra, err)

    def session(self) -> Response:
        return self._call("GET", "/v1/session")

    def bars(self, limit: int) -> Response:
        return self._call("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload: dict) -> Response:
        return self._call("POST", "/v1/predictions", payload=payload)

    def post_evidence(self, payload: dict) -> Response:
        return self._call("POST", "/v1/agent-events", payload=payload)
