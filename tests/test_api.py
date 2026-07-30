"""
tests/test_api.py — end-to-end wiring of the /score hot path.

We build the app but do NOT enter the TestClient context manager, so startup (which would
hit MLflow/Redis) does not run; instead we inject app.state directly with a fake Redis and a
tiny inline model. That exercises the real router, dependencies, schema, feature store, model
and decision engine together, with zero live infra.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from app.core.decision import DecisionEngine
from app.core.model import FraudModel
from app.main import create_app
from ml.features import FEATURE_ORDER
from tests.fakes import FakeRedis

PAYLOAD = {
    "card_id": "card_A", "amount": 500, "merchant": "Store",
    "lat": 40.71, "lon": -74.00, "ts": "2026-07-16T22:00:00Z",
}


def _tiny_model() -> XGBClassifier:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(FEATURE_ORDER)))
    y = (X[:, 0] > 0.5).astype(int)
    m = XGBClassifier(n_estimators=15, max_depth=3, random_state=0)
    m.fit(X, y)
    return m


@pytest.fixture
def client(settings) -> TestClient:
    app = create_app()
    app.state.redis = FakeRedis()
    app.state.model = FraudModel(model=_tiny_model(), version="test-1")
    app.state.decision = DecisionEngine()
    return TestClient(app)  # no 'with' -> startup events do not fire


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metrics_exposed(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "score_requests_total" in r.text


def test_score_happy_path(client):
    r = client.post("/score", json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) >= {
        "transaction_id", "fraud_score", "decision", "model_version", "top_features", "latency_ms"
    }
    assert 0.0 <= body["fraud_score"] <= 1.0
    assert body["decision"] in {"APPROVE", "REVIEW", "DECLINE"}
    assert body["model_version"] == "test-1"
    assert len(body["top_features"]) == 5


def test_score_validation_rejects_bad_lat(client):
    r = client.post("/score", json={**PAYLOAD, "lat": 999})
    assert r.status_code == 422  # pydantic auto-validation


def test_score_503_when_redis_missing(settings):
    app = create_app()
    app.state.redis = None                       # simulate Redis unavailable
    app.state.model = FraudModel(model=_tiny_model(), version="test-1")
    app.state.decision = DecisionEngine()
    r = TestClient(app).post("/score", json=PAYLOAD)
    assert r.status_code == 503
