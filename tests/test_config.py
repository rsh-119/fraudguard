"""Tests for app/config.py — validation, fail-fast, and the decision policy."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings
from tests.conftest import TEST_ENV


def test_valid_settings_build(settings):
    assert settings.redis_url.startswith("redis://")
    assert settings.review_threshold < settings.decline_threshold


def test_missing_redis_url_fails_fast(monkeypatch):
    # Ensure no env var / .env satisfies redis_url, then require it to raise.
    monkeypatch.delenv("REDIS_URL", raising=False)
    bad = {k: v for k, v in TEST_ENV.items() if k != "redis_url"}
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)


def test_thresholds_must_be_ordered():
    bad = {**TEST_ENV, "review_threshold": 0.8, "decline_threshold": 0.5}
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)


def test_thresholds_bounded():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{**TEST_ENV, "decline_threshold": 1.5})
