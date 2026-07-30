"""
app/metrics.py — Prometheus instrumentation for FraudGuard.

Metrics are not optional. They are how on-call knows the system is alive and meeting
its SLO *before* a customer complains. We ship them on day one even if no dashboard
consumes them yet, because you cannot retrofit observability during an incident.

Exposed series (scraped at GET /metrics):
  score_requests_total{decision=...}  Counter  — one inc per /score call, by outcome
  score_latency_seconds               Histogram— end-to-end /score latency (SLO: <100ms)
  feature_store_cache_size            Gauge    — rough Redis key count (capacity signal)

We use the default global registry: metric objects are module-level singletons created
once per process, which is the idiomatic prometheus_client pattern and keeps /metrics a
one-liner.
"""

from __future__ import annotations

import functools
import time
from typing import Awaitable, Callable, TypeVar

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# --- Series -----------------------------------------------------------------
score_requests_total = Counter(
    "score_requests_total",
    "Total /score requests, labelled by resulting decision (or ERROR).",
    labelnames=["decision"],
)

# Buckets are hand-picked around the 100ms SLO so the histogram has resolution exactly
# where we care: is p95/p99 under 100ms? Default prometheus buckets top out too coarse.
score_latency_seconds = Histogram(
    "score_latency_seconds",
    "End-to-end latency of the /score endpoint in seconds.",
    buckets=(0.005, 0.010, 0.025, 0.050, 0.075, 0.100, 0.150, 0.250, 0.500, 1.0),
)

feature_store_cache_size = Gauge(
    "feature_store_cache_size",
    "Approximate number of keys in the Redis feature store (capacity/health signal).",
)

R = TypeVar("R")


def observe_score(decision: str, latency_seconds: float) -> None:
    """Record one scored request: increment its decision counter and its latency."""
    score_requests_total.labels(decision=decision).inc()
    score_latency_seconds.observe(latency_seconds)


def instrument_score(
    decision_from: Callable[[R], str] = lambda result: getattr(result, "decision", "UNKNOWN"),
) -> Callable[[Callable[..., Awaitable[R]]], Callable[..., Awaitable[R]]]:
    """Decorator for the async /score handler.

    Times the call, then records latency + a decision-labelled count. On exception it
    still records latency and counts the request as decision="ERROR" before re-raising,
    so a failing endpoint is visible in metrics rather than silently absent.

        @instrument_score()
        async def score(txn: Transaction) -> ScoreResponse: ...
    """
    def decorator(fn: Callable[..., Awaitable[R]]) -> Callable[..., Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs) -> R:
            start = time.perf_counter()
            try:
                result = await fn(*args, **kwargs)
            except Exception:
                observe_score("ERROR", time.perf_counter() - start)
                raise
            observe_score(decision_from(result), time.perf_counter() - start)
            return result

        return wrapper

    return decorator


def render_latest() -> tuple[bytes, str]:
    """Return (payload, content_type) for the GET /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
