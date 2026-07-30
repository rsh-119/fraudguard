"""
tests/conftest.py — shared fixtures.

The `settings` fixture injects known-good test config WITHOUT requiring a real Redis or
Postgres to be running. It works by setting the test values as environment variables and
priming the real, lru_cache-backed get_settings() singleton — NOT by monkeypatching the
`app.config.get_settings` attribute. The distinction matters: modules like app/core/auth.py
and app/main.py do `from app.config import get_settings`, which binds the function object at
import time. Patching the module attribute never reaches those bound references, so they'd
keep calling the real get_settings() with an empty environment and blow up on the required
redis_url/database_url. Priming the cache fixes every caller regardless of how they imported.
"""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings


TEST_ENV = {
    "redis_url": "redis://localhost:6379/15",   # db 15 = throwaway test db
    "database_url": "postgresql+psycopg2://test:test@localhost:5432/fraudguard_test",
    "mlflow_tracking_uri": "http://localhost:5000",
    "model_name": "fraudguard",
    "model_version": "latest",
    "review_threshold": 0.30,
    "decline_threshold": 0.70,
    "app_env": "test",
    "log_level": "DEBUG",
}


@pytest.fixture
def settings(monkeypatch) -> Settings:
    """Validated Settings from TEST_ENV, wired into the real get_settings() singleton.

    Sets each value as an env var (env vars outrank the .env file in pydantic-settings) and
    clears the lru_cache so the first get_settings() call inside the test rebuilds from them.
    Every caller of get_settings() — however it imported the symbol — then sees test config.
    """
    for key, value in TEST_ENV.items():
        monkeypatch.setenv(key.upper(), str(value))
    get_settings.cache_clear()
    s = get_settings()
    yield s
    get_settings.cache_clear()


@pytest.fixture
def admin_env(tmp_path, monkeypatch):
    """Real SQLite-backed env for /admin/* integration tests (no live infra needed).

    Creates a throwaway SQLite DB with all tables, points the real get_settings() at it,
    and resets the cached engine so each test gets an isolated database.
    """
    import app.db as db

    db_file = tmp_path / "admin_test.db"
    monkeypatch.setenv("REDIS_URL", "redis://x")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key")

    get_settings.cache_clear()
    db._engine = None
    db.init_db()
    yield
    get_settings.cache_clear()
    db._engine = None


@pytest.fixture
def admin_client(admin_env):
    """TestClient over the real app (startup not run — admin routes need only the DB)."""
    from fastapi.testclient import TestClient

    from app.main import create_app

    return TestClient(create_app())
