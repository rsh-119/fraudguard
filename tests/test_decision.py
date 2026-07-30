"""Tests for app/core/decision.py — the decision policy and threshold validation."""

from __future__ import annotations

import pytest

from app.core.decision import APPROVE, DECLINE, REVIEW, DecisionEngine


@pytest.mark.parametrize(
    "prob,expected",
    [
        (0.00, APPROVE),
        (0.29, APPROVE),
        (0.30, REVIEW),   # review boundary is inclusive
        (0.69, REVIEW),
        (0.70, DECLINE),  # decline boundary is inclusive
        (0.99, DECLINE),
    ],
)
def test_default_policy_boundaries(prob, expected):
    assert DecisionEngine().decide(prob) == expected


def test_engine_from_settings_uses_config_thresholds(settings):
    engine = DecisionEngine.from_settings(settings)
    assert engine.review_threshold == settings.review_threshold
    assert engine.decline_threshold == settings.decline_threshold
    assert engine.decide(0.5) == REVIEW


def test_engine_rejects_unordered_thresholds():
    with pytest.raises(ValueError):
        DecisionEngine(review_threshold=0.8, decline_threshold=0.5)
