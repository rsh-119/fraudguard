"""
app/crud/review.py — review-queue queries.

The queue shows analysts the riskiest UNREVIEWED transactions first. fraud_score lives on
the `decisions` table (not `transactions`), so get_pending_reviews joins the two on txn_id
and sorts by fraud_score DESC — analysts triage the model's most-confident fraud calls first.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select, update

from app.db import decisions as d
from app.db import feedback as f
from app.db import transactions as t


def get_pending_reviews(conn, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    stmt = (
        select(
            t.c.txn_id, t.c.card_id, t.c.amount, t.c.merchant, t.c.ts, t.c.created_at,
            d.c.fraud_score, d.c.decision, d.c.top_features,
        )
        .select_from(t.join(d, t.c.txn_id == d.c.txn_id))
        .where(t.c.reviewed.is_(False))
        .order_by(d.c.fraud_score.desc(), t.c.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return [dict(r) for r in conn.execute(stmt).mappings().all()]


def count_pending(conn) -> int:
    return conn.execute(
        select(func.count()).select_from(t).where(t.c.reviewed.is_(False))
    ).scalar_one()


def get_review_stats(conn) -> dict[str, Any]:
    def _count(sel):
        return conn.execute(sel).scalar_one()

    pending = _count(select(func.count()).select_from(t).where(t.c.reviewed.is_(False)))
    reviewed = _count(select(func.count()).select_from(t).where(t.c.reviewed.is_(True)))
    fraud = _count(select(func.count()).select_from(f).where(f.c.is_fraud.is_(True)))
    legit = _count(select(func.count()).select_from(f).where(f.c.is_fraud.is_(False)))
    avg_score = conn.execute(select(func.avg(d.c.fraud_score))).scalar()
    return {
        "pending": pending, "reviewed": reviewed,
        "fraud_labeled": fraud, "legit_labeled": legit,
        "avg_score": round(float(avg_score), 4) if avg_score is not None else 0.0,
    }


def mark_reviewed(conn, transaction_id: str, analyst_id: int) -> dict[str, Any] | None:
    """Idempotent: marking twice yields the same state. Returns None if txn not found."""
    exists = conn.execute(select(t.c.txn_id).where(t.c.txn_id == transaction_id)).first()
    if exists is None:
        return None
    now = datetime.now(timezone.utc)
    conn.execute(
        update(t)
        .where(t.c.txn_id == transaction_id)
        .values(reviewed=True, reviewed_at=now, reviewed_by_analyst_id=analyst_id)
    )
    return {"transaction_id": transaction_id, "reviewed_at": now, "analyst_id": analyst_id}
