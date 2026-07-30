"""
app/crud/users.py — analyst account CRUD + password hashing.

Passwords are hashed with pbkdf2_sha256 (passlib): salted, many-iteration, and PURE PYTHON
so it needs no compiled backend (unlike bcrypt, which isn't installed here). We NEVER store
or log a plaintext password — only the hash goes to the DB, and verify() compares in constant
time.
"""

from __future__ import annotations

from typing import Any

from passlib.context import CryptContext
from sqlalchemy import insert, select

from app.db import users

_pwd = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")


def hash_password(password: str) -> str:
    return _pwd.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return _pwd.verify(plain_password, hashed_password)


def get_user_by_email(conn, email: str) -> dict[str, Any] | None:
    row = conn.execute(select(users).where(users.c.email == email)).mappings().first()
    return dict(row) if row else None


def create_user(conn, email: str, password: str) -> dict[str, Any]:
    """Insert a new analyst. Raises ValueError if the email already exists."""
    if get_user_by_email(conn, email) is not None:
        raise ValueError("Email already exists")
    result = conn.execute(
        insert(users)
        .values(email=email, hashed_password=hash_password(password), is_active=True)
        .returning(users.c.id, users.c.email, users.c.created_at)
    )
    return dict(result.mappings().first())
