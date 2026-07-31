"""
app/db.py — Postgres persistence (SQLAlchemy CORE, deliberately not the ORM).

Requirement #10 says keep it lean / no heavy ORM. So we use Core: explicit Table
definitions and insert() statements over a lazily-created Engine. No declarative models,
no session/identity-map machinery, no lazy-loading surprises on the hot path.

The engine is created on first use (get_engine) — importing this module does NOT open a
connection, so the API can boot and serve /score even while Postgres is still coming up.
Persistence is best-effort and off the hot path (see app/api/score.py); if the DB is down,
scoring still works and we just log the write failure.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    MetaData,
    String,
    Table,
    Text,
    func,
    insert,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

# top_features is JSONB on Postgres (production — GIN-indexable, supports `->`/`@>`
# queries like "top_features->>'velocity_1h' > 0.4" in Phase 4) and falls back to plain
# JSON on SQLite (dev/tests), where JSONB DDL doesn't exist. with_variant keeps one column
# definition working across both dialects.
_TOP_FEATURES = JSON().with_variant(JSONB(), "postgresql")

# One row per scored transaction (the raw txn we were asked to score).
transactions = Table(
    "transactions",
    metadata,
    Column("txn_id", String, primary_key=True),
    Column("card_id", String, index=True, nullable=False),
    Column("amount", Float, nullable=False),
    Column("merchant", String, nullable=False),
    Column("lat", Float, nullable=False),
    Column("lon", Float, nullable=False),
    Column("country", String, nullable=False),
    Column("ts", DateTime(timezone=True), nullable=False),
    # --- Phase 3 review tracking (analyst workflow) ---
    Column("reviewed", Boolean, nullable=False, default=False),
    Column("reviewed_at", DateTime(timezone=True), nullable=True),
    Column("reviewed_by_analyst_id", Integer, ForeignKey("users.id"), nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

# One row per decision (the model's output + how we acted on it).
decisions = Table(
    "decisions",
    metadata,
    Column("txn_id", String, primary_key=True),
    Column("fraud_score", Float, nullable=False),
    Column("decision", String, nullable=False),
    Column("model_version", String, nullable=False),
    Column("latency_ms", Float, nullable=False),
    # Top-5 SHAP contributions {feature: signed_impact} — shown to analysts in the review
    # queue so they see WHY the model flagged a txn. JSONB on Postgres, JSON on SQLite.
    Column("top_features", _TOP_FEATURES, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

# Analyst accounts (Phase 3). Passwords are ALWAYS stored hashed (pbkdf2_sha256) — see
# app/crud/users.py. Plain passwords never touch the DB or the logs.
users = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("email", String, unique=True, nullable=False, index=True),
    Column("hashed_password", String, nullable=False),
    Column("is_active", Boolean, nullable=False, default=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

# Analyst labels — the ground-truth training signal for Phase 4 retraining.
# Append-only: one row per label event (who said fraud/legit about which txn, and why).
feedback = Table(
    "feedback",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("transaction_id", String, ForeignKey("transactions.txn_id"), nullable=False, index=True),
    Column("is_fraud", Boolean, nullable=False, index=True),
    Column("analyst_id", Integer, ForeignKey("users.id"), nullable=False, index=True),
    Column("notes", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), index=True),
)

# Indexes that make the review queue fast:
#  - filter unreviewed transactions (WHERE reviewed = false)
Index("ix_transactions_reviewed", transactions.c.reviewed)
#  - sort candidates by risk (ORDER BY fraud_score DESC) — fraud_score lives on decisions,
#    which the review query joins to transactions on txn_id.
Index("ix_decisions_fraud_score", decisions.c.fraud_score.desc())
#  - a card's recent history newest-first (card-activity analytics + Phase 4 feature replay).
Index("ix_transactions_card_created", transactions.c.card_id, transactions.c.created_at.desc())

_engine = None


def get_engine():
    """Lazily create (once) and return the SQLAlchemy Engine."""
    global _engine
    if _engine is None:
        from sqlalchemy import create_engine
        from app.config import get_settings

        url = get_settings().database_url
        if url.startswith("sqlite"):
            # SQLite (local/dev/tests) is single-thread by default; our persistence runs
            # in a worker thread, so relax that. Its pool classes don't take pool_size/
            # max_overflow, so we DON'T pass them here — bounded pooling is a Postgres concern.
            connect_args = {"check_same_thread": False}
            pool_kwargs: dict[str, Any] = {}
        else:
            # Production Postgres: bound the connection pool so a burst of concurrent
            # requests can't exhaust server connections and stall.
            #   pool_size=10     steady-state connections kept open
            #   max_overflow=20  extra transient connections under load (hard cap = 30)
            #   pool_recycle=1h  drop connections before Postgres' server-side idle timeout
            connect_args = {}
            pool_kwargs = {"pool_size": 10, "max_overflow": 20, "pool_recycle": 3600}
        _engine = create_engine(
            url,
            pool_pre_ping=True,   # validate a connection before handing it out (both DBs)
            future=True,
            connect_args=connect_args,
            **pool_kwargs,
        )
    return _engine


def init_db() -> None:
    """Create tables if absent. Best-effort — callers log failures, don't crash."""
    metadata.create_all(get_engine())


def insert_transaction(conn, row: dict[str, Any]) -> None:
    conn.execute(insert(transactions), row)


def insert_decision(conn, row: dict[str, Any]) -> None:
    conn.execute(insert(decisions), row)
