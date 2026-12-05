"""Minimal thread-safe Prometheus text-exposition metrics (no external dependency)."""
from __future__ import annotations

import threading

_LOCK = threading.Lock()
_REGISTRY: list = []


def _fmt_labels(labels: dict) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{str(v).replace(chr(92), chr(92)*2).replace(chr(34), chr(92)+chr(34))}"'
                     for k, v in sorted(labels.items()))
    return "{" + inner + "}"


class _Metric:
    kind = "untyped"

    def __init__(self, name, help_, init_labels=()):
        self.name, self.help = name, help_
        self.values: dict[tuple, float] = {}
        for lab in init_labels:
            self.values[tuple(sorted(lab.items()))] = 0.0
        _REGISTRY.append(self)

    def render(self):
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]
        with _LOCK:
            items = list(self.values.items()) or [((), 0.0)]
        for key, v in items:
            lines.append(f"{self.name}{_fmt_labels(dict(key))} {v}")
        return lines


class Counter(_Metric):
    kind = "counter"

    def inc(self, amount=1.0, **labels):
        k = tuple(sorted(labels.items()))
        with _LOCK:
            self.values[k] = self.values.get(k, 0.0) + amount


class Gauge(_Metric):
    kind = "gauge"

    def set(self, value, **labels):
        k = tuple(sorted(labels.items()))
        with _LOCK:
            self.values[k] = float(value)

    def clear(self):
        with _LOCK:
            self.values.clear()


class Histogram:
    kind = "histogram"

    def __init__(self, name, help_, buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 90)):
        self.name, self.help, self.buckets = name, help_, list(buckets)
        self.counts = [0] * len(self.buckets)
        self.sum, self.count = 0.0, 0
        _REGISTRY.append(self)

    def observe(self, v: float):
        with _LOCK:
            self.sum += v
            self.count += 1
            for i, b in enumerate(self.buckets):
                if v <= b:
                    self.counts[i] += 1

    def render(self):
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        with _LOCK:
            for b, c in zip(self.buckets, self.counts):
                lines.append(f'{self.name}_bucket{{le="{b}"}} {c}')
            lines.append(f'{self.name}_bucket{{le="+Inf"}} {self.count}')
            lines.append(f"{self.name}_sum {self.sum}")
            lines.append(f"{self.name}_count {self.count}")
        return lines


def render_all() -> str:
    out = []
    for m in _REGISTRY:
        out.extend(m.render())
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ required metrics
PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records by status",
                      [{"status": "PREDICTED"}, {"status": "ABSTAINED"}])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Invalid rows/snapshots seen")
DRIFT = Gauge("nvda_drift_detected", "1 if the latest drift check detected drift")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes",
                   [{"outcome": "promoted"}, {"outcome": "rejected"}, {"outcome": "failed"}])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration excluding polling")
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction POST attempts")
# additional
DRIFT_STAT = Gauge("nvda_drift_statistic", "Drift component statistic")
DRIFT_THRESHOLD = Gauge("nvda_drift_threshold", "Drift component threshold")
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrain requests blocked for insufficient data")
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)")
MODEL_TRAINED_THROUGH = Gauge("nvda_model_trained_through_timestamp", "Unix time of serving model training cutoff")
LAST_PROB = Gauge("nvda_last_probability_up", "Last predicted probability_up")
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier score on matured predictions")
MATURED = Gauge("nvda_matured_predictions", "Number of matured (labelled) predictions")
ROLLING_ACC = Gauge("nvda_rolling_accuracy", "Rolling accuracy on matured predictions")
EVIDENCE_PENDING = Gauge("nvda_evidence_outbox_pending", "Central evidence records not yet delivered")
EVIDENCE_FAILURES = Counter("nvda_evidence_delivery_failures_total", "Failed evidence POST attempts")
AGENT_UP = Gauge("nvda_agent_running", "1 while the agent loop is alive")
LAST_EVENT_TS = Gauge("nvda_last_event_processed_timestamp", "Unix time last event was processed")
