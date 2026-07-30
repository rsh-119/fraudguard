"""
app/api/admin_feedback.py — analyst labels (the Phase 4 training signal).

  POST /admin/feedback/{txn_id}   label a txn fraud/legit (+ optional notes)
  GET  /admin/feedback/stats      collection-rate monitoring

Every submission is logged (who, which txn, the label) as the audit trail for "who labeled
what". Notes are free text and stored verbatim — Phase 4 mines them for patterns. All routes
require a valid Bearer token.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.auth import get_current_user
from app.crud import feedback as feedback_crud
from app.deps import get_conn
from app.logging import get_logger
from app.schemas.admin import FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/admin/feedback", tags=["admin"])
logger = get_logger()


@router.post("/{transaction_id}", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def submit_feedback(
    transaction_id: str,
    body: FeedbackRequest,
    user=Depends(get_current_user), conn=Depends(get_conn),
) -> FeedbackResponse:
    try:
        record = feedback_crud.create_feedback(
            conn, transaction_id, body.is_fraud, user["analyst_id"], body.notes
        )
    except LookupError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transaction not found")
    logger.info(
        "feedback submitted",
        extra={"analyst_id": user["analyst_id"], "txn_id": transaction_id,
               "is_fraud": body.is_fraud, "has_notes": bool(body.notes)},
    )
    return FeedbackResponse(**record)


@router.get("/stats")
def stats(user=Depends(get_current_user), conn=Depends(get_conn)) -> dict:
    return feedback_crud.get_feedback_stats(conn)
