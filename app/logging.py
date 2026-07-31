"""
app/logging.py — structured JSON logging with per-request tracing.

Why JSON (not human text lines):
  In production you don't `tail -f` a fraud API — you ship logs to Loki/ELK/Datadog and
  query them: "show p99 latency for DECLINE decisions in the last hour", "trace request
  abc-123 across services". That requires machine-parseable fields, so every line is one
  JSON object with stable keys.

Why a request_id contextvar:
  One /score call touches Redis, the model, SHAP, and (async) Postgres. To debug "why did
  txn X get declined" you need every log line for that request stitched together. We stamp
  a request_id into a contextvar at the edge; the formatter attaches it automatically, so
  call sites never have to thread it through.

PII / compliance rules (enforced by helpers, not left to discipline):
  - NEVER log a full card number. Use hash_card_id() -> short salted-ish digest.
  - NEVER log an exact amount. Use bucket_amount() -> coarse band. Exact amounts are
    sensitive and, combined with timestamps, re-identifying.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# Holds the id of the request currently being processed on this task/thread.
_request_id: ContextVar[str] = ContextVar("request_id", default="-")

# Reserved LogRecord attributes we must not re-emit as "extra" custom fields.
_STANDARD_ATTRS = set(
    logging.makeLogRecord({}).__dict__.keys()
) | {"message", "asctime", "taskName"}


def set_request_id(request_id: str | None = None) -> str:
    """Set (or generate) the request_id for the current context. Returns it."""
    rid = request_id or uuid.uuid4().hex
    _request_id.set(rid)
    return rid


def get_request_id() -> str:
    return _request_id.get()


def hash_card_id(card_id: str) -> str:
    """Deterministic, non-reversible short id for a card. Safe to log/aggregate."""
    return hashlib.sha256(str(card_id).encode("utf-8")).hexdigest()[:16]


def bucket_amount(amount: float) -> str:
    """Coarsen an amount into a band so exact values never hit the logs."""
    a = float(amount)
    if a < 10:
        return "<10"
    if a < 50:
        return "10-50"
    if a < 100:
        return "50-100"
    if a < 500:
        return "100-500"
    if a < 1000:
        return "500-1000"
    return ">=1000"


class JsonFormatter(logging.Formatter):
    """Render each LogRecord as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }
        # Merge any structured fields passed via logger.info(..., extra={...}).
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger. Call once at startup.

    Idempotent: replaces existing handlers so re-running (e.g. under reload) doesn't
    double-log.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())


def get_logger(name: str = "fraudguard") -> logging.Logger:
    """Return a named logger. Assumes configure_logging() ran at startup."""
    return logging.getLogger(name)


def log_request(
    *,
    request_id: str,
    card_id: str,
    fraud_score: float,
    decision: str,
    latency_ms: float,
    model_version: str,
    amount: float | None = None,
    level: int = logging.INFO,
) -> None:
    """Emit one structured line for a scored request.

    card_id is HASHED and the amount is BUCKETED (never exact) — the two PII rules, enforced
    here so every /score call logs safely by construction.
    """
    set_request_id(request_id)
    fields = {
        "card_id_hash": hash_card_id(card_id),
        "fraud_score": round(float(fraud_score), 4),
        "decision": decision,
        "latency_ms": round(float(latency_ms), 2),
        "model_version": model_version,
    }
    if amount is not None:
        fields["amount_bucket"] = bucket_amount(amount)  # coarse band, never the exact value
    get_logger().log(level, "score", extra=fields)
