"""Durable evidence: JSONL logs, idempotent submission store, central evidence outbox."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name))


def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class JsonlLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, obj: dict):
        line = json.dumps(obj, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]


class SubmissionStore:
    """One file per (session_id, event_id): exact payload persisted BEFORE sending, receipt after."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, session_id, event_id) -> Path:
        return self.root / _safe(session_id) / f"{_safe(event_id)}.json"

    def get(self, session_id, event_id) -> dict | None:
        p = self._path(session_id, event_id)
        return json.loads(p.read_text()) if p.exists() else None

    def save_pending(self, payload: dict) -> dict:
        existing = self.get(payload["session_id"], payload["event_id"])
        if existing:  # never overwrite a decided payload
            return existing
        rec = {"payload": payload, "receipt": None, "created_at": utcnow(), "final_error": None}
        atomic_write_json(self._path(payload["session_id"], payload["event_id"]), rec)
        return rec

    def save_receipt(self, session_id, event_id, receipt: dict):
        rec = self.get(session_id, event_id)
        rec["receipt"] = receipt
        rec["accepted_at_local"] = utcnow()
        atomic_write_json(self._path(session_id, event_id), rec)

    def save_final_error(self, session_id, event_id, err: str):
        rec = self.get(session_id, event_id)
        rec["final_error"] = err
        atomic_write_json(self._path(session_id, event_id), rec)


class Outbox:
    """Central evidence envelopes waiting for delivery (survives restarts)."""

    def __init__(self, root: Path):
        self.pending = Path(root) / "pending"
        self.done = Path(root) / "done"
        self.failed = Path(root) / "failed"
        for d in (self.pending, self.done, self.failed):
            d.mkdir(parents=True, exist_ok=True)
        self._seq_file = Path(root) / "seq.txt"
        self._lock = threading.Lock()

    def next_seq(self) -> int:
        with self._lock:
            n = int(self._seq_file.read_text()) + 1 if self._seq_file.exists() else 1
            self._seq_file.write_text(str(n))
            return n

    def put(self, envelope: dict):
        atomic_write_json(self.pending / f"{_safe(envelope['evidence_id'])}.json", envelope)

    def list_pending(self) -> list[Path]:
        return sorted(self.pending.glob("*.json"), key=lambda p: p.stat().st_mtime)

    def mark(self, path: Path, ok: bool):
        os.replace(path, (self.done if ok else self.failed) / path.name)
