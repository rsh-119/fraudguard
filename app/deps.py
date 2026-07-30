"""
app/deps.py — FastAPI dependencies.

These pull the process-wide singletons (Redis client, loaded model, decision engine) that
main.py builds ONCE at startup and stashes on app.state. Building a FraudModel or Redis
connection per request would be a disaster for the 100ms budget, so the hot path only ever
*reads* these here.

Failure semantics map to the spec's HTTP codes:
  - Redis missing (startup ping failed / not wired) -> 503 Service Unavailable
  - Model missing (startup should have failed already) -> 500 Internal Server Error
"""

from __future__ import annotations

from typing import Iterator

from fastapi import HTTPException, Request


def get_redis(request: Request):
    client = getattr(request.app.state, "redis", None)
    if client is None:
        raise HTTPException(status_code=503, detail="feature store (Redis) unavailable")
    return client


def get_model(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=500, detail="model not loaded")
    return model


def get_decision_engine(request: Request):
    engine = getattr(request.app.state, "decision", None)
    if engine is None:
        raise HTTPException(status_code=500, detail="decision engine not configured")
    return engine


def get_db() -> Iterator:
    """Yield a short-lived Core connection.

    Provided for completeness/health checks. NOTE: it is intentionally NOT used on the
    /score hot path — persistence there runs off the response in its own connection so we
    never open a DB connection before returning a decision.
    """
    from app.db import get_engine

    conn = get_engine().connect()
    try:
        yield conn
    finally:
        conn.close()


def get_conn() -> Iterator:
    """Yield a TRANSACTIONAL Core connection for /admin/* routes.

    engine.begin() commits on clean exit and rolls back if the handler raises. These admin
    endpoints are NOT latency-critical (unlike /score), so opening a connection per request
    here is fine.
    """
    from app.db import get_engine

    with get_engine().begin() as conn:
        yield conn
