"""
app/core/auth.py — JWT creation/verification + the get_current_user dependency.

JWT flow (why each piece exists):
  - A JWT has three dot-separated parts: header (alg=HS256), payload (our claims), and a
    signature = HMAC_SHA256(header.payload, JWT_SECRET_KEY). Because the signature depends
    on the secret, a client cannot forge or tamper with claims without knowing the secret.
  - On login we mint a token whose payload carries `sub` (analyst email), `analyst_id`
    (so every action is attributable), plus `iat`/`exp`. The client sends it back as
    `Authorization: Bearer <token>` on every /admin/* call.
  - verify_token re-derives the signature and checks it + expiry. If it matches, we trust
    the claims without a DB lookup (stateless auth).

HS256 (symmetric) is appropriate for a single backend that both signs and verifies. In
production with multiple services or an external IdP, switch to RS256 (asymmetric) so only
the auth server holds the private key.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from jose.exceptions import ExpiredSignatureError

from app.config import get_settings

# auto_error=True -> a missing/malformed Authorization header yields 403 before we run.
_bearer = HTTPBearer(auto_error=True)


def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    """Mint a signed JWT. `data` should include `sub` (email) and `analyst_id`."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(hours=settings.jwt_expiry_hours))
    payload = {**data, "iat": now, "exp": expire}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def verify_token(token: str) -> dict:
    """Verify signature + expiry, returning the claims. 401 on expired/invalid."""
    settings = get_settings()
    try:
        return jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    except ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(_bearer),
) -> dict:
    """FastAPI dependency: unwrap the Bearer token and return {email, analyst_id}.

    Put `user = Depends(get_current_user)` on any /admin/* route to require auth.
    """
    claims = verify_token(creds.credentials)
    return {"email": claims.get("sub"), "analyst_id": claims.get("analyst_id")}
