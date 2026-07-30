"""Tests for app/schemas/transaction.py — country default + timestamp handling."""

from __future__ import annotations

from datetime import timezone

import pytest
from pydantic import ValidationError

from app.schemas.transaction import DEFAULT_COUNTRY, ScoreRequest


PAYLOAD = {
    "card_id": "card_A",
    "amount": 500,
    "merchant": "Store",
    "lat": 40.71,
    "lon": -74.00,
    "ts": "2026-07-16T22:00:00Z",
}


def test_country_defaults_when_omitted():
    req = ScoreRequest(**PAYLOAD)          # no country in payload
    assert req.country is None                   # request reflects what client sent
    txn = req.to_transaction()
    assert txn.country == DEFAULT_COUNTRY         # spine gets a concrete value


def test_explicit_country_is_kept():
    req = ScoreRequest(**{**PAYLOAD, "country": "CA"})
    assert req.to_transaction().country == "CA"


def test_iso_z_timestamp_is_tz_aware():
    txn = ScoreRequest(**PAYLOAD).to_transaction()
    assert txn.ts.tzinfo is not None
    assert txn.ts.astimezone(timezone.utc).hour == 22


def test_naive_timestamp_assumed_utc():
    txn = ScoreRequest(**{**PAYLOAD, "ts": "2026-07-16T22:00:00"}).to_transaction()
    assert txn.ts.tzinfo is not None
    assert txn.ts.hour == 22


def test_rejects_nonpositive_amount():
    with pytest.raises(ValidationError):
        ScoreRequest(**{**PAYLOAD, "amount": 0})


def test_rejects_out_of_range_lat():
    with pytest.raises(ValidationError):
        ScoreRequest(**{**PAYLOAD, "lat": 999})
