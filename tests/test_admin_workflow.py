"""
End-to-end analyst workflow over HTTP: register -> login -> review queue -> mark reviewed
-> feedback -> analytics. Plus auth enforcement. Real SQLite DB (admin_client fixture).
"""

from __future__ import annotations

from datetime import datetime, timezone

CREDS = {"email": "analyst@fraudguard.io", "password": "supersecret1"}


def _auth_headers(client) -> dict:
    client.post("/admin/auth/register", json=CREDS)
    token = client.post("/admin/auth/login", json=CREDS).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _seed(n: int = 2) -> list[str]:
    """Insert n scored transactions (txn + decision) directly, newest risk first."""
    from app.db import decisions, get_engine, transactions

    ids = []
    with get_engine().begin() as conn:
        for i in range(n):
            tid = f"txn-{i}"
            ids.append(tid)
            conn.execute(transactions.insert().values(
                txn_id=tid, card_id=f"4111111111110{i:03d}", amount=100.0 * (i + 1),
                merchant=f"Merchant{i}", lat=40.0, lon=-74.0, country="US",
                ts=datetime.now(timezone.utc), reviewed=False,
            ))
            conn.execute(decisions.insert().values(
                txn_id=tid, fraud_score=0.9 - 0.1 * i,
                decision="DECLINE" if i == 0 else "REVIEW",
                model_version="test", latency_ms=5.0, top_features={"amount": 1.23},
            ))
    return ids


def test_review_requires_auth(admin_client):
    # Missing token -> 401 (not authenticated). Semantically correct: 401 = no/invalid
    # credentials, 403 = authenticated but forbidden.
    assert admin_client.get("/admin/review/pending").status_code == 401
    # A garbage token is also rejected.
    bad = {"Authorization": "Bearer not.a.jwt"}
    assert admin_client.get("/admin/review/pending", headers=bad).status_code == 401


def test_full_analyst_workflow(admin_client):
    headers = _auth_headers(admin_client)
    _seed(2)

    # Review queue: sorted by fraud_score DESC, PII masked
    r = admin_client.get("/admin/review/pending", headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_pending"] == 2
    first = body["transactions"][0]
    assert first["transaction_id"] == "txn-0"           # highest score first
    assert first["fraud_score"] == 0.9
    assert first["card_id_hash"] and "4111" not in first["card_id_hash"]  # masked
    assert first["amount_band"] == "100-500"            # bucketed, not exact 100.0
    assert first["top_features"] == {"amount": 1.23}    # SHAP shown to analyst

    # Mark the top one reviewed
    r = admin_client.patch("/admin/review/txn-0/reviewed", headers=headers, json={})
    assert r.status_code == 200
    assert r.json()["transaction_id"] == "txn-0"

    # Pending drops to 1
    r = admin_client.get("/admin/review/pending", headers=headers)
    assert r.json()["total_pending"] == 1

    # Label it fraud
    r = admin_client.post("/admin/feedback/txn-0", headers=headers,
                          json={"is_fraud": True, "notes": "card used two states apart in 3 min"})
    assert r.status_code == 201, r.text
    assert r.json()["is_fraud"] is True

    # Feedback stats reflect the label
    r = admin_client.get("/admin/feedback/stats", headers=headers)
    stats = r.json()
    assert stats["total_feedback"] == 1 and stats["fraud_labeled"] == 1

    # Analytics: model-flagged rate by merchant
    r = admin_client.get("/admin/analytics/fraud-by-merchant", headers=headers)
    merchants = {m["merchant"]: m for m in r.json()["merchants"]}
    assert merchants["Merchant0"]["flagged_rate"] == 1.0   # DECLINE
    assert merchants["Merchant1"]["flagged_rate"] == 0.0   # REVIEW

    # Card activity summary
    r = admin_client.get("/admin/analytics/card-activity", headers=headers)
    assert r.json()["total_transactions"] == 2
    assert r.json()["total_unique_cards"] == 2


def test_feedback_unknown_txn_404(admin_client):
    headers = _auth_headers(admin_client)
    r = admin_client.post("/admin/feedback/does-not-exist", headers=headers,
                          json={"is_fraud": False})
    assert r.status_code == 404


def test_mark_reviewed_unknown_txn_404(admin_client):
    headers = _auth_headers(admin_client)
    r = admin_client.patch("/admin/review/nope/reviewed", headers=headers, json={})
    assert r.status_code == 404
