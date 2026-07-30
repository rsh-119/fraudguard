"""Tests for app/logging.py — JSON shape, request_id, and PII helpers."""

from __future__ import annotations

import json
import logging

from app.logging import (
    JsonFormatter,
    bucket_amount,
    hash_card_id,
    set_request_id,
)


def _format(record: logging.LogRecord) -> dict:
    return json.loads(JsonFormatter().format(record))


def test_log_line_is_json_with_expected_keys():
    set_request_id("req-123")
    rec = logging.makeLogRecord(
        {"name": "fraudguard", "levelno": logging.INFO, "levelname": "INFO", "msg": "scored"}
    )
    out = _format(rec)
    assert out["message"] == "scored"
    assert out["level"] == "INFO"
    assert out["request_id"] == "req-123"
    assert "ts" in out


def test_extra_fields_are_merged():
    rec = logging.makeLogRecord(
        {"name": "fraudguard", "levelno": 20, "levelname": "INFO", "msg": "x",
         "decision": "DECLINE", "latency_ms": 42}
    )
    out = _format(rec)
    assert out["decision"] == "DECLINE"
    assert out["latency_ms"] == 42


def test_hash_card_id_is_stable_and_not_reversible():
    h = hash_card_id("4111111111111111")
    assert h == hash_card_id("4111111111111111")
    assert "4111" not in h
    assert len(h) == 16


def test_bucket_amount_never_reveals_exact_value():
    assert bucket_amount(4.99) == "<10"
    assert bucket_amount(75) == "50-100"
    assert bucket_amount(2500) == ">=1000"
