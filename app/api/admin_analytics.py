"""
app/api/admin_analytics.py — ops dashboards (JSON in, clients visualize).

  GET /admin/analytics/fraud-by-merchant?days=7   top merchants by model-flagged rate
  GET /admin/analytics/fraud-by-hour?days=7        flagged rate by hour-of-day
  GET /admin/analytics/card-activity               card/txn volume summary
  GET /admin/analytics/model-performance           latest offline metrics (MLflow)

"Fraud" here = the model's FLAGGED (DECLINE) rate, not confirmed fraud — transactions carry
no ground-truth label (see app/crud/analytics.py). Endpoints require a Bearer token.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.auth import get_current_user
from app.crud import analytics as analytics_crud
from app.deps import get_conn

router = APIRouter(prefix="/admin/analytics", tags=["admin"])


@router.get("/fraud-by-merchant")
def fraud_by_merchant(days: int = 7, user=Depends(get_current_user), conn=Depends(get_conn)) -> dict:
    return {"days": days, "merchants": analytics_crud.flagged_by_merchant(conn, days=days)}


@router.get("/fraud-by-hour")
def fraud_by_hour(days: int = 7, user=Depends(get_current_user), conn=Depends(get_conn)) -> dict:
    return {"days": days, "hours": analytics_crud.flagged_by_hour(conn, days=days)}


@router.get("/card-activity")
def card_activity(user=Depends(get_current_user), conn=Depends(get_conn)) -> dict:
    return analytics_crud.card_activity(conn)


@router.get("/model-performance")
def model_performance(user=Depends(get_current_user)) -> dict:
    return analytics_crud.model_performance()
