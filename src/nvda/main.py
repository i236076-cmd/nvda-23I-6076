"""Entrypoint: validate configuration, start the agent thread and the REST API."""
from __future__ import annotations

import sys
import threading

from werkzeug.serving import make_server

from .agent import Agent
from .api import create_app
from .config import load_settings


def main():
    s = load_settings()
    errs = s.validate()
    if errs:
        # replay without credentials is rejected clearly, never silently
        print("CONFIGURATION ERROR: " + "; ".join(errs), file=sys.stderr, flush=True)
        sys.exit(2)
    print(f"[nvda] starting roll_no={s.roll_no} mode={s.data_mode} dataset={s.dataset_path} "
          f"evidence={s.evidence_path} api_url={'set' if s.market_api_url else 'unset'}", flush=True)
    agent = Agent(s)
    t = threading.Thread(target=agent.run, daemon=True, name="agent")
    t.start()
    server = make_server("0.0.0.0", s.api_port, create_app(agent), threaded=True)
    print(f"[nvda] API listening on :{s.api_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
