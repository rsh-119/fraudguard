"""
app/api/admin_review.py — the analyst review queue.

  GET   /admin/review/pending          riskiest unreviewed txns (fraud_score DESC)
  GET   /admin/review/stats            pending/reviewed/label counts
  PATCH /admin/review/{txn_id}/reviewed  mark a txn reviewed (idempotent)

PII masking (why): analysts triage from this data all day; screenshots and copy/paste happen.
So the response NEVER carries a raw card number or an exact amount — card_id is hashed and
amount is bucketed. Enough to judge risk, nothing that re-identifies a cardholder.
All routes require a valid Bearer token.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.auth import get_current_user
from app.crud import review as review_crud
from app.deps import get_conn
from app.logging import bucket_amount, get_logger, hash_card_id
from app.schemas.admin import (
    MarkReviewedRequest,
    MarkReviewedResponse,
    PendingResponse,
    ReviewItem,
)

router = APIRouter(prefix="/admin/review", tags=["admin"])
logger = get_logger()


@router.get("/pending", response_model=PendingResponse)
def pending(
    limit: int = 100, offset: int = 0,
    user=Depends(get_current_user), conn=Depends(get_conn),
) -> PendingResponse:
    limit = max(1, min(limit, 500))  # clamp page size
    rows = review_crud.get_pending_reviews(conn, limit=limit, offset=offset)
    items = [
        ReviewItem(
            transaction_id=r["txn_id"],
            card_id_hash=hash_card_id(r["card_id"]),
            amount_band=bucket_amount(r["amount"]),
            merchant=r["merchant"],
            fraud_score=r["fraud_score"],
            decision=r["decision"],
            top_features=r.get("top_features"),
            ts=r["ts"],
            created_at=r["created_at"],
        )
        for r in rows
    ]
    logger.info("review queue fetched",
                extra={"analyst_id": user["analyst_id"], "returned": len(items)})
    return PendingResponse(
        transactions=items,
        total_pending=review_crud.count_pending(conn),
        page={"limit": limit, "offset": offset},
    )


@router.get("/stats")
def stats(user=Depends(get_current_user), conn=Depends(get_conn)) -> dict:
    return review_crud.get_review_stats(conn)


@router.get("/{transaction_id}/detail")
def detail(
    transaction_id: str,
    user=Depends(get_current_user), conn=Depends(get_conn),
) -> dict:
    """Full drill-down: the transaction + the whole history of its card (timestamped).

    PII rules still apply — card is hashed, amounts are bucketed. Merchant location
    (lat/lon/country) is the MERCHANT's, not the cardholder's, so it's safe to show.
    """
    data = review_crud.get_card_detail(conn, transaction_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found")
    txn, summ = data["txn"], data["summary"]
    logger.info("txn detail viewed",
                extra={"analyst_id": user["analyst_id"], "txn_id": transaction_id})
    return {
        "transaction": {
            "transaction_id": txn["txn_id"],
            "card_id_hash": hash_card_id(txn["card_id"]),
            "amount_band": bucket_amount(txn["amount"]),
            "merchant": txn["merchant"],
            "country": txn["country"], "lat": txn["lat"], "lon": txn["lon"],
            "ts": txn["ts"], "created_at": txn["created_at"],
            "fraud_score": txn["fraud_score"], "decision": txn["decision"],
            "model_version": txn["model_version"], "latency_ms": txn["latency_ms"],
            "top_features": txn.get("top_features"),
            "reviewed": txn["reviewed"], "reviewed_at": txn.get("reviewed_at"),
        },
        "card": {
            "card_id_hash": hash_card_id(data["card_id"]),
            "total_transactions": summ["n"],
            "distinct_merchants": summ["merchants"],
            "flagged_count": data["flagged"],
            "first_seen": summ["first_seen"], "last_seen": summ["last_seen"],
        },
        "history": [
            {"transaction_id": h["txn_id"], "merchant": h["merchant"],
             "amount_band": bucket_amount(h["amount"]), "ts": h["ts"],
             "fraud_score": h["fraud_score"], "decision": h["decision"], "reviewed": h["reviewed"]}
            for h in data["history"]
        ],
    }


@router.patch("/{transaction_id}/reviewed", response_model=MarkReviewedResponse)
def mark_reviewed(
    transaction_id: str,
    body: MarkReviewedRequest | None = None,
    user=Depends(get_current_user), conn=Depends(get_conn),
) -> MarkReviewedResponse:
    result = review_crud.mark_reviewed(conn, transaction_id, user["analyst_id"])
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found")
    logger.info("txn marked reviewed",
                extra={"analyst_id": user["analyst_id"], "txn_id": transaction_id})
    return MarkReviewedResponse(**result)
