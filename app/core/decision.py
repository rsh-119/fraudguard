"""
app/core/decision.py — the decision engine (probability -> action).

One definition of the decision policy, mirroring how ml/features.py is the one definition
of features. The API never inlines threshold comparisons; it calls DecisionEngine.decide().

Thresholds default to the same values as app.config.Settings so DecisionEngine() works
standalone (pure logic, no infra/env needed — handy for tests and quick checks). In the
running service, main.py constructs it FROM settings so config stays the runtime source of
truth: DecisionEngine(settings.review_threshold, settings.decline_threshold).
"""

from __future__ import annotations

APPROVE = "APPROVE"
REVIEW = "REVIEW"
DECLINE = "DECLINE"


class DecisionEngine:
    def __init__(self, review_threshold: float = 0.30, decline_threshold: float = 0.70):
        if not (0.0 <= review_threshold < decline_threshold <= 1.0):
            raise ValueError(
                f"require 0 <= review ({review_threshold}) < decline "
                f"({decline_threshold}) <= 1"
            )
        self.review_threshold = review_threshold
        self.decline_threshold = decline_threshold

    @classmethod
    def from_settings(cls, settings=None) -> "DecisionEngine":
        from app.config import get_settings

        s = settings or get_settings()
        return cls(s.review_threshold, s.decline_threshold)

    def decide(self, fraud_probability: float) -> str:
        """prob < review -> APPROVE; [review, decline) -> REVIEW; >= decline -> DECLINE."""
        if fraud_probability >= self.decline_threshold:
            return DECLINE
        if fraud_probability >= self.review_threshold:
            return REVIEW
        return APPROVE
