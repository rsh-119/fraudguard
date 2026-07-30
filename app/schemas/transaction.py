"""
app/schemas/transaction.py — the /score request & response contracts.

╔═══════════════════════════════════════════════════════════════════════════════╗
║ ScoreRequest carries ONLY RAW transaction fields — the data a payment processor ║
║ already has at authorisation time. It must NEVER contain precomputed features   ║
║ (velocity_*, amount_vs_card_avg, geo_distance, speed_kmh, …). Computing features ║
║ is the SERVER's job, done once in ml/features.py (the spine) so training and     ║
║ serving can't diverge. A client that could send features could also (accidentally║
║ or maliciously) send inconsistent ones — so the contract forbids it.            ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from ml.features import Transaction

# Server-side default when the client omits `country`. Dataset is US-only today, so
# is_new_country is ~0 regardless (see docs/ARCHITECTURE.md). Move to config if the
# service ever ingests multi-region traffic.
DEFAULT_COUNTRY = "US"


class Decision(str, Enum):
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    DECLINE = "DECLINE"


class ScoreRequest(BaseModel):
    """Raw transaction to score. NO computed features — see module banner."""

    card_id: str = Field(..., min_length=1, description="Opaque card identifier")
    amount: float = Field(..., gt=0, description="Transaction amount (> 0)")
    merchant: str = Field(..., min_length=1)
    lat: float = Field(..., ge=-90, le=90, description="Merchant latitude")
    lon: float = Field(..., ge=-180, le=180, description="Merchant longitude")
    ts: datetime = Field(..., description="Transaction time (ISO 8601; 'Z'/offset accepted)")
    # Optional per the prior product decision; validated to 2 chars WHEN provided,
    # otherwise filled server-side with DEFAULT_COUNTRY.
    country: str | None = Field(
        default=None, min_length=2, max_length=2,
        description="2-letter region code. Optional — defaults server-side if omitted.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "card_id": "card_A",
                "amount": 500,
                "merchant": "Store",
                "lat": 40.71,
                "lon": -74.00,
                "country": "US",
                "ts": "2026-07-16T22:00:00Z",
            }
        }
    }

    def resolved_country(self) -> str:
        return self.country or DEFAULT_COUNTRY

    def to_transaction(self) -> Transaction:
        """Convert to the domain Transaction the feature spine consumes.

        Naive timestamps are assumed UTC so `.timestamp()/.hour/.weekday()` match the
        training path (which parsed timestamps as tz-aware UTC).
        """
        ts = self.ts if self.ts.tzinfo is not None else self.ts.replace(tzinfo=timezone.utc)
        return Transaction(
            card_id=self.card_id,
            amount=self.amount,
            merchant=self.merchant,
            lat=self.lat,
            lon=self.lon,
            country=self.resolved_country(),
            ts=ts,
        )


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_score: float = Field(..., ge=0.0, le=1.0)
    decision: Decision
    model_version: str
    top_features: dict[str, float] = Field(
        ..., description="Top-5 SHAP contributions {feature: signed_impact}"
    )
    latency_ms: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "b1f2…",
                "fraud_score": 0.9789,
                "decision": "DECLINE",
                "model_version": "run:13b5ebda",
                "top_features": {"amount": 3.0184, "hour_of_day": 0.8141},
                "latency_ms": 12.4,
            }
        }
    }
