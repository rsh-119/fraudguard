"""
app/crud/feedback.py — analyst labels (the Phase 4 training signal).

Append-only: each call records one label event (who called a txn fraud/legit, and why).
Phase 4 reads get_feedback_for_retraining() to assemble a labelled set and retrain.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import func, insert, select

from app.db import feedback as f
from app.db import transactions as t


def create_feedback(
    conn, transaction_id: str, is_fraud: bool, analyst_id: int, notes: str | None = None
) -> dict[str, Any]:
    """Insert a label. Raises LookupError if the transaction doesn't exist."""
    exists = conn.execute(select(t.c.txn_id).where(t.c.txn_id == transaction_id)).first()
    if exists is None:
        raise LookupError("Transaction not found")
    row = conn.execute(
        insert(f)
        .values(transaction_id=transaction_id, is_fraud=is_fraud, analyst_id=analyst_id, notes=notes)
        .returning(f.c.id, f.c.created_at)
    ).mappings().first()
    return {
        "id": row["id"], "transaction_id": transaction_id, "is_fraud": is_fraud,
        "analyst_id": analyst_id, "created_at": row["created_at"],
    }


def get_feedback_for_retraining(conn, since: datetime | None = None) -> list[dict[str, Any]]:
    stmt = select(f)
    if since is not None:
        stmt = stmt.where(f.c.created_at >= since)
    return [dict(r) for r in conn.execute(stmt).mappings().all()]


def get_feedback_stats(conn) -> dict[str, Any]:
    total = conn.execute(select(func.count()).select_from(f)).scalar_one()
    fraud = conn.execute(
        select(func.count()).select_from(f).where(f.c.is_fraud.is_(True))
    ).scalar_one()
    avg_notes = conn.execute(
        select(func.avg(func.length(func.coalesce(f.c.notes, ""))))
    ).scalar()
    return {
        "total_feedback": total,
        "fraud_labeled": fraud,
        "legit_labeled": total - fraud,
        "avg_notes_length": round(float(avg_notes), 1) if avg_notes is not None else 0.0,
    }
