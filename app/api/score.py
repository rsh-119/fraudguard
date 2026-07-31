"""
app/api/score.py — POST /score, the hot path (target < 100ms).

Flow (order matters):
  READ (Redis) -> COMPUTE (spine) -> PREDICT (model) -> DECIDE -> RETURN.
No Postgres on the hot path. History write-back (Redis) and audit persistence (Postgres)
happen AFTER the response, in a background thread, and never affect the caller.

Two senior decisions worth calling out:
  1. The background work owns its OWN Redis/DB handles. A FastAPI `Depends(get_db)` session
     is closed as soon as the response is sent — using it inside an after-response task would
     hit a closed connection. So we don't pass request-scoped handles into the task.
  2. Persistence (psycopg2) and the Redis write-back are synchronous/blocking, so we run them
     via asyncio.to_thread — scheduling them on the event loop directly would block it.
"""

from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from redis.exceptions import RedisError

from app.core.feature_store import FeatureStore
from app.deps import get_decision_engine, get_model, get_redis
from app.logging import get_logger, log_request
from app.metrics import observe_score
from app.schemas.transaction import ScoreRequest, ScoreResponse

router = APIRouter()
logger = get_logger()


@router.post("/score", response_model=ScoreResponse)
async def score(
    req: ScoreRequest,
    request: Request,
    redis=Depends(get_redis),
    model=Depends(get_model),
    decision_engine=Depends(get_decision_engine),
) -> ScoreResponse:
    txn_id = str(uuid.uuid4())
    start = time.perf_counter()

    # (3) raw request -> domain Transaction (country defaulted server-side)
    txn = req.to_transaction()
    store = FeatureStore(redis)

    # (4) READ + COMPUTE features from Redis — Redis down => 503
    try:
        features = store.get_features(txn)
    except RedisError as exc:
        observe_score("ERROR", time.perf_counter() - start)
        logger.error("feature store error", extra={"txn_id": txn_id, "error": str(exc)})
        raise HTTPException(status_code=503, detail="feature store unavailable") from exc

    # (5) PREDICT + (6) DECIDE — model failure => 500
    try:
        fraud_score, top = model.predict(features)
    except Exception as exc:  # model should be healthy post-startup; surface loudly
        observe_score("ERROR", time.perf_counter() - start)
        logger.error("model predict error", extra={"txn_id": txn_id, "error": str(exc)})
        raise HTTPException(status_code=500, detail="scoring failed") from exc

    decision = decision_engine.decide(fraud_score)
    top_features = {c.feature: round(float(c.contribution), 4) for c in top}

    # (7) latency, (8) log, (9) metrics — all before returning
    latency_ms = (time.perf_counter() - start) * 1000
    log_request(
        request_id=txn_id,
        card_id=txn.card_id,
        fraud_score=fraud_score,
        decision=decision,
        latency_ms=latency_ms,
        model_version=model.version,
        amount=txn.amount,   # logged as a coarse bucket (PII rule), never the exact value
    )
    observe_score(decision, latency_ms / 1000)

    # (11) AFTER return: write history back to Redis + persist audit rows (off hot path)
    asyncio.create_task(
        asyncio.to_thread(
            _after_response, redis, txn, txn_id, fraud_score, decision,
            model.version, latency_ms, top_features,
        )
    )

    # (10) RETURN immediately
    return ScoreResponse(
        transaction_id=txn_id,
        fraud_score=round(float(fraud_score), 6),
        decision=decision,
        model_version=model.version,
        top_features=top_features,
        latency_ms=round(latency_ms, 2),
    )


def _after_response(
    redis, txn, txn_id: str, fraud_score: float, decision: str, model_version: str,
    latency_ms: float, top_features: dict,
) -> None:
    """Runs in a worker thread after the response is sent. Never raises into the request."""
    # Feature-store write-back: record this txn so future requests see it in velocity/geo
    # windows. Without this, online windows never accumulate. Off the hot path by design.
    try:
        FeatureStore(redis).record(txn)
    except Exception as exc:  # noqa: BLE001 — best-effort, must not crash the worker
        logger.warning("feature store write-back failed", extra={"txn_id": txn_id, "error": str(exc)})

    # Postgres audit trail (best-effort; scoring already succeeded).
    persist_txn_and_decision(txn_id, txn, fraud_score, decision, model_version, latency_ms, top_features)


def persist_txn_and_decision(
    txn_id: str, txn, fraud_score: float, decision: str, model_version: str,
    latency_ms: float, top_features: dict,
) -> None:
    """Insert the transaction + decision rows in one transaction. Log failures, don't raise."""
    from app.db import get_engine, insert_decision, insert_transaction

    try:
        engine = get_engine()
        with engine.begin() as conn:  # BEGIN/COMMIT (or ROLLBACK on error)
            insert_transaction(conn, {
                "txn_id": txn_id, "card_id": txn.card_id, "amount": txn.amount,
                "merchant": txn.merchant, "lat": txn.lat, "lon": txn.lon,
                "country": txn.country, "ts": txn.ts,
            })
            insert_decision(conn, {
                "txn_id": txn_id, "fraud_score": float(fraud_score), "decision": decision,
                "model_version": model_version, "latency_ms": float(latency_ms),
                "top_features": top_features,
            })
    except Exception as exc:  # noqa: BLE001 — persistence must never break scoring
        logger.warning("persistence failed", extra={"txn_id": txn_id, "error": str(exc)})
