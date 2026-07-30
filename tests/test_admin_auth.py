"""Integration tests for /admin/auth — register, login, and their failure modes."""

from __future__ import annotations

CREDS = {"email": "analyst@fraudguard.io", "password": "supersecret1"}


def test_admin_health_open(admin_client):
    r = admin_client.get("/admin/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_register_then_login(admin_client):
    r = admin_client.post("/admin/auth/register", json=CREDS)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["email"] == CREDS["email"]
    assert isinstance(body["analyst_id"], int)

    r = admin_client.post("/admin/auth/login", json=CREDS)
    assert r.status_code == 200, r.text
    tok = r.json()
    assert tok["token_type"] == "bearer"
    assert tok["expires_in"] == 24 * 3600
    assert tok["access_token"].count(".") == 2  # header.payload.signature


def test_duplicate_email_conflict(admin_client):
    admin_client.post("/admin/auth/register", json=CREDS)
    r = admin_client.post("/admin/auth/register", json=CREDS)
    assert r.status_code == 409


def test_weak_password_rejected(admin_client):
    r = admin_client.post("/admin/auth/register", json={**CREDS, "password": "short"})
    assert r.status_code == 422  # pydantic min_length


def test_login_wrong_password_401(admin_client):
    admin_client.post("/admin/auth/register", json=CREDS)
    r = admin_client.post("/admin/auth/login", json={**CREDS, "password": "wrongpass1"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid credentials"


def test_login_unknown_user_401_same_message(admin_client):
    # No account enumeration: unknown user returns the same 401 as a wrong password.
    r = admin_client.post("/admin/auth/login", json={"email": "nobody@x.io", "password": "whatever1"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid credentials"
