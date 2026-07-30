"""FraudGuard Phase 2 — real-time fraud detection API.

Package layout (Phase 2):
  app/config.py    — typed, validated configuration (single source of truth)
  app/logging.py   — structured JSON logging with request_id tracing
  app/metrics.py   — Prometheus counters/histograms/gauges
  (later tiers add: feature_store, model, decision, db, api)
"""

__version__ = "0.2.0"
