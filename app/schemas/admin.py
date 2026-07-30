"""
app/schemas/admin.py — request/response models for /admin/* endpoints.

We use a plain `str` for email (a light '@' check) rather than pydantic's EmailStr, which
would pull in the `email-validator` package — not in requirements, and overkill for an
internal analyst tool.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=8, description="At least 8 characters")

    @field_validator("email")
    @classmethod
    def _looks_like_email(cls, v: str) -> str:
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("invalid email address")
        return v.lower()


class RegisterResponse(BaseModel):
    analyst_id: int
    email: str
    created_at: datetime


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # seconds


# --- Review queue --------------------------------------------------------------
class ReviewItem(BaseModel):
    """A queued transaction, with PII masked (hashed card, bucketed amount)."""

    transaction_id: str
    card_id_hash: str          # SHA256[:16] — never the raw card number
    amount_band: str           # coarse band — never the exact amount
    merchant: str
    fraud_score: float
    decision: str
    top_features: dict[str, float] | None = None
    ts: datetime
    created_at: datetime


class PendingResponse(BaseModel):
    transactions: list[ReviewItem]
    total_pending: int
    page: dict[str, int]       # {limit, offset}


class MarkReviewedRequest(BaseModel):
    notes: str | None = None   # optional; ignored for now (feedback carries the reasoning)


class MarkReviewedResponse(BaseModel):
    transaction_id: str
    reviewed_at: datetime
    analyst_id: int


# --- Feedback ------------------------------------------------------------------
class FeedbackRequest(BaseModel):
    is_fraud: bool
    notes: str | None = None


class FeedbackResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    analyst_id: int
    created_at: datetime
