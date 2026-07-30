"""Unit tests for app/core/auth.py — token round-trip, expiry, tampering."""

from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app.core.auth import create_access_token, get_current_user, verify_token


def test_token_round_trip(settings):
    token = create_access_token({"sub": "a@b.com", "analyst_id": 7})
    claims = verify_token(token)
    assert claims["sub"] == "a@b.com"
    assert claims["analyst_id"] == 7
    assert "exp" in claims and "iat" in claims


def test_expired_token_rejected(settings):
    token = create_access_token({"sub": "a@b.com", "analyst_id": 1},
                                expires_delta=timedelta(seconds=-5))
    with pytest.raises(HTTPException) as exc:
        verify_token(token)
    assert exc.value.status_code == 401
    assert exc.value.detail == "Token expired"


def test_invalid_token_rejected(settings):
    with pytest.raises(HTTPException) as exc:
        verify_token("not.a.jwt")
    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid token"


def test_get_current_user_unwraps_claims(settings):
    token = create_access_token({"sub": "a@b.com", "analyst_id": 42})
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    user = get_current_user(creds)
    assert user == {"email": "a@b.com", "analyst_id": 42}
