"""Runtime configuration (from environment) and FROZEN decision policy.

Runtime settings (URL, token, session, poll interval, paths) come from the environment and may be
changed by the instructor without source changes. The decision policy below (validation, drift,
retraining and promotion criteria) is deliberately hard-coded: it is frozen in the submitted
implementation and cannot be overridden at runtime during replay. Rationale is in DECISIONS.md.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "1.0"
SYMBOL = "NVDA"


# --------------------------------------------------------------------------------------------
# FROZEN POLICY (do not read from env)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Policy:
    # features / data sufficiency
    feature_lookback: int = 21          # sessions needed to compute every feature for one row
    min_train_rows: int = 250           # minimum labelled rows to (re)train
    min_new_labels_for_retrain: int = 3  # new matured labels since incumbent cutoff before retrain allowed
    # validation: abstain if any invalid row falls inside the feature lookback window of as_of
    # drift detection
    drift_window: int = 30              # most recent valid sessions compared with the reference
    drift_min_window: int = 15          # need at least this many recent returns to test
    ks_alpha_coeff: float = 1.628       # c(alpha=0.01) for two-sample KS critical value
    ks_min_stat: float = 0.25           # practical-significance floor on KS D
    vol_ratio_high: float = 2.0         # recent/ref return std ratio considered drift
    vol_ratio_low: float = 0.4
    perf_window: int = 20               # matured predictions in rolling Brier
    perf_min_labels: int = 10
    perf_brier_max: float = 0.30        # rolling Brier above this = performance (bias) drift
    bias_max_abs: float = 0.25          # |mean(p) - mean(y)| on matured labels
    alert_cooldown_events: int = 5      # persistent drift re-alerts after this many events
    # quality gate for candidate promotion
    gate_holdout: int = 60              # last N labelled rows held out (chronological)
    gate_margin_vs_baseline: float = 0.005  # candidate Brier <= baseline Brier + margin
    gate_abs_brier_max: float = 0.26
    gate_margin_vs_incumbent: float = 0.005  # candidate <= incumbent(out-of-sample) + margin
    gate_min_incumbent_oos: int = 10    # incumbent compared only on rows after its cutoff
    gate_prob_min: float = 0.02         # candidate must not output degenerate probabilities
    gate_prob_max: float = 0.98
    baseline_window: int = 60           # base-rate baseline uses last 60 labels (instructor rule)


POLICY = Policy()


# --------------------------------------------------------------------------------------------
# Runtime config
# --------------------------------------------------------------------------------------------
@dataclass
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    model_dir: Path
    mlflow_tracking_uri: str
    api_port: int

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"

    def validate(self) -> list[str]:
        errs = []
        if not self.roll_no:
            errs.append("ROLL_NO is required")
        if self.data_mode not in ("offline", "replay"):
            errs.append("DATA_MODE must be 'offline' or 'replay'")
        if self.replay:
            for name, val in (("MARKET_API_URL", self.market_api_url),
                              ("MARKET_API_TOKEN", self.market_api_token),
                              ("SESSION_ID", self.session_id)):
                if not val:
                    errs.append(f"{name} is required in replay mode")
        if not (1 <= self.bars_limit <= 1500):
            errs.append("BARS_LIMIT must be in 1..1500")
        if self.poll_seconds <= 0:
            errs.append("POLL_SECONDS must be positive")
        return errs


def load_settings(env: dict | None = None) -> Settings:
    e = os.environ if env is None else env
    evidence = Path(e.get("EVIDENCE_PATH", "/evidence"))
    return Settings(
        roll_no=str(e.get("ROLL_NO", "")).strip(),
        data_mode=e.get("DATA_MODE", "offline").strip().lower(),
        dataset_path=Path(e.get("DATASET_PATH", "/data/nvda.csv")),
        market_api_url=e.get("MARKET_API_URL", "").strip().rstrip("/"),
        market_api_token=e.get("MARKET_API_TOKEN", "").strip(),
        session_id=e.get("SESSION_ID", "").strip(),
        poll_seconds=float(e.get("POLL_SECONDS", "5") or 5),
        bars_limit=int(e.get("BARS_LIMIT", "750") or 750),
        evidence_path=evidence,
        model_dir=Path(e.get("MODEL_DIR", str(evidence / "models"))),
        mlflow_tracking_uri=e.get("MLFLOW_TRACKING_URI", ""),
        api_port=int(e.get("API_PORT", "8000")),
    )
