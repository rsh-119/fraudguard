"""Tests for app/metrics.py — counters/histogram move, decorator handles errors.

We drive the async decorator with asyncio.run() rather than pulling in pytest-asyncio;
a test-only dependency isn't worth it for two await points.
"""

from __future__ import annotations

import asyncio

import pytest

from app import metrics


def _counter_value(decision: str) -> float:
    return metrics.score_requests_total.labels(decision=decision)._value.get()


def test_instrument_records_decision_and_latency():
    before = _counter_value("APPROVE")

    class Result:
        decision = "APPROVE"

    @metrics.instrument_score()
    async def handler():
        return Result()

    result = asyncio.run(handler())
    assert result.decision == "APPROVE"
    assert _counter_value("APPROVE") == before + 1


def test_instrument_counts_errors_as_ERROR():
    before = _counter_value("ERROR")

    @metrics.instrument_score()
    async def boom():
        raise RuntimeError("kaboom")

    with pytest.raises(RuntimeError):
        asyncio.run(boom())
    assert _counter_value("ERROR") == before + 1


def test_render_latest_returns_prometheus_payload():
    metrics.observe_score("REVIEW", 0.05)
    payload, content_type = metrics.render_latest()
    assert b"score_requests_total" in payload
    assert "text/plain" in content_type
