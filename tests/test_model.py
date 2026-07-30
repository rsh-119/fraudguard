"""Tests for app/model.py — prediction shape + SHAP top-5, using a tiny inline model."""

from __future__ import annotations

import numpy as np
import pytest
from xgboost import XGBClassifier

from app.core.model import FraudModel
from ml.features import FEATURE_ORDER


@pytest.fixture(scope="module")
def service() -> FraudModel:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURE_ORDER)))
    # a learnable signal on 'amount' (index 0) so SHAP has something to attribute
    y = (X[:, 0] + rng.normal(scale=0.3, size=400) > 0.5).astype(int)
    model = XGBClassifier(n_estimators=20, max_depth=3, random_state=0)
    model.fit(X, y)
    return FraudModel(model=model, version="test")


def _features(**overrides) -> dict[str, float]:
    f = {name: 0.0 for name in FEATURE_ORDER}
    f.update(overrides)
    return f


def test_predict_proba_in_range(service):
    p = service.predict_proba(_features(amount=3.0))
    assert 0.0 <= p <= 1.0


def test_explain_returns_top5_sorted(service):
    contribs = service.explain(_features(amount=3.0, velocity_1h=5))
    assert len(contribs) == 5
    assert all(c.feature in FEATURE_ORDER for c in contribs)
    mags = [abs(c.contribution) for c in contribs]
    assert mags == sorted(mags, reverse=True)  # descending by |contribution|


def test_score_bundles_prob_and_explanations(service):
    result = service.score(_features(amount=5.0))
    assert 0.0 <= result.fraud_probability <= 1.0
    assert len(result.explanations) == 5


def test_predict_returns_score_and_top_features_tuple(service):
    score, top_features = service.predict(_features(amount=5.0))
    assert 0.0 <= score <= 1.0
    assert len(top_features) == 5
    assert all(hasattr(c, "feature") and hasattr(c, "contribution") for c in top_features)
