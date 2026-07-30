"""
app/api/admin_auth.py — analyst authentication.

  POST /admin/auth/register  (DEV ONLY)  create an analyst account
  POST /admin/auth/login                 verify credentials -> JWT

Security notes:
  - Login returns the SAME 401 whether the email is unknown or the password is wrong, so an
    attacker can't enumerate valid analyst emails.
  - Registration is open for dev convenience. In production, disable it (hand-provision
    accounts or front with an IdP) — gate behind APP_ENV or remove the route.
  - We log auth events (success + failure) so brute-force attempts are visible; we log the
    email but NEVER the password.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import get_settings
from app.crud import users as users_crud
from app.deps import get_conn
from app.core.auth import create_access_token
from app.logging import get_logger
from app.schemas.admin import (
    LoginRequest,
    RegisterRequest,
    RegisterResponse,
    TokenResponse,
)

router = APIRouter(prefix="/admin/auth", tags=["admin"])
logger = get_logger()


@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, conn=Depends(get_conn)) -> RegisterResponse:
    try:
        user = users_crud.create_user(conn, body.email, body.password)
    except ValueError:
        # Duplicate email. 409 is safe to reveal on the (dev-only) register path.
        logger.info("register rejected: duplicate", extra={"email": body.email})
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already exists")
    logger.info("analyst registered", extra={"email": body.email, "analyst_id": user["id"]})
    return RegisterResponse(analyst_id=user["id"], email=user["email"], created_at=user["created_at"])


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, conn=Depends(get_conn)) -> TokenResponse:
    settings = get_settings()
    email = body.email.lower()
    user = users_crud.get_user_by_email(conn, email)

    # Same response for "no such user" and "wrong password" — no account enumeration.
    if user is None or not users_crud.verify_password(body.password, user["hashed_password"]):
        logger.info("login failed", extra={"email": email, "reason": "bad_credentials"})
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    if not user["is_active"]:
        logger.info("login failed", extra={"email": email, "reason": "inactive"})
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    token = create_access_token({"sub": email, "analyst_id": user["id"]})
    logger.info("login ok", extra={"email": email, "analyst_id": user["id"]})
    return TokenResponse(access_token=token, expires_in=settings.jwt_expiry_hours * 3600)
