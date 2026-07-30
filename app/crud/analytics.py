"""
app/crud/analytics.py — ops dashboards.

IMPORTANT semantics: `transactions` has NO ground-truth is_fraud (fraud is only known later,
via analyst feedback). So these endpoints report the model's FLAGGED rate — the share of txns
the model DECLINEd — not confirmed fraud. That's an honest, always-available signal ("where is
the model raising the most alarms"). True confirmed-fraud rate comes from feedback once it
accumulates (Phase 4).

Queries are cross-DB (Postgres + SQLite): merchant/card aggregates run in SQL; the hour
breakdown aggregates in Python to avoid dialect-specific date extraction. On 555k rows these
are seconds-scale; Phase 4 should cache them (fraud patterns don't change minute-to-minute).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import case, func, select

from app.db import decisions as d
from app.db import transactions as t

_DECLINE = "DECLINE"


def _cutoff(days: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


def flagged_by_merchant(conn, days: int = 7, limit: int = 10) -> list[dict[str, Any]]:
    """Top merchants by model-flagged rate — highest-risk segments to watch."""
    flagged = func.sum(case((d.c.decision == _DECLINE, 1), else_=0))
    total = func.count()
    rows = conn.execute(
        select(t.c.merchant, total.label("cnt"), flagged.label("flagged"))
        .select_from(t.join(d, t.c.txn_id == d.c.txn_id))
        .where(t.c.ts >= _cutoff(days))
        .group_by(t.c.merchant)
    ).all()
    out = [
        {"merchant": m, "transaction_count": int(c),
         "flagged_rate": round((fl or 0) / c, 4) if c else 0.0}
        for (m, c, fl) in rows
    ]
    out.sort(key=lambda r: r["flagged_rate"], reverse=True)
    return out[:limit]


def flagged_by_hour(conn, days: int = 7) -> list[dict[str, Any]]:
    """Flagged rate by hour-of-day (0–23). Aggregated in Python for DB portability."""
    rows = conn.execute(
        select(t.c.ts, d.c.decision)
        .select_from(t.join(d, t.c.txn_id == d.c.txn_id))
        .where(t.c.ts >= _cutoff(days))
    ).all()
    buckets = {h: [0, 0] for h in range(24)}  # hour -> [count, flagged]
    for ts, decision in rows:
        h = ts.hour
        buckets[h][0] += 1
        if decision == _DECLINE:
            buckets[h][1] += 1
    return [
        {"hour": h, "transaction_count": cnt,
         "flagged_rate": round(fl / cnt, 4) if cnt else 0.0}
        for h, (cnt, fl) in sorted(buckets.items())
    ]


def card_activity(conn) -> dict[str, Any]:
    total = conn.execute(select(func.count()).select_from(t)).scalar_one()
    unique = conn.execute(select(func.count(func.distinct(t.c.card_id)))).scalar_one()
    per_card = select(func.count().label("cnt")).select_from(t).group_by(t.c.card_id).subquery()
    max_txns = conn.execute(select(func.max(per_card.c.cnt))).scalar()
    return {
        "total_unique_cards": int(unique),
        "total_transactions": int(total),
        "avg_txns_per_card": round(total / unique, 2) if unique else 0.0,
        "max_txns_per_card": int(max_txns or 0),
    }


def model_performance() -> dict[str, Any]:
    """Latest offline metrics from MLflow (test PR-AUC etc.). Static until Phase 4 retrains."""
    try:
        from mlflow import MlflowClient

        from app.config import get_settings

        client = MlflowClient(tracking_uri=get_settings().mlflow_tracking_uri)
        exp = client.get_experiment_by_name("fraudguard_offline")
        runs = client.search_runs(
            [exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1
        )
        m = runs[0].data.metrics
        return {
            "run_id": runs[0].info.run_id[:8],
            "pr_auc": m.get("test_pr_auc"),
            "recall_at_1pct_fpr": m.get("test_recall_at_1pct_fpr"),
            "precision_top_100": m.get("test_precision_top_100"),
            "precision_top_500": m.get("test_precision_top_500"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": "metrics unavailable", "detail": str(exc)}
