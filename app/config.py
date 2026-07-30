"""
app/config.py — the single source of truth for FraudGuard configuration.

Why pydantic-settings BaseSettings (not dotenv.load_dotenv() + os.getenv()):
  - Type-safe: REDIS_URL is a str, thresholds are floats, coerced & validated once.
  - Fail-fast: a missing REDIS_URL or an invalid threshold raises at construction,
    not at 2am when the first request dereferences a None.
  - Self-documenting: the Settings class *is* the list of every knob the service has.
  - Testable: tests build Settings(**overrides) directly or set env vars — no globals
    to monkeypatch mid-module.

Design decision — lazy singleton instead of import-time instantiation:
  A naive `settings = Settings()` at module top validates at import, but it also means
  *importing anything* from this package requires a fully-populated environment — which
  makes unit tests, `--help`, and tooling miserable. Instead we expose get_settings(),
  memoised with lru_cache. The app calls it once at startup (still fail-fast, before we
  accept traffic); tests clear the cache and inject their own values. Same safety,
  far less friction. See tests/conftest.py for the override pattern.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, loaded from environment / .env and validated."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,   # REDIS_URL and redis_url both map to `redis_url`
        extra="ignore",         # unknown env vars don't blow up the service
    )

    # --- Infrastructure endpoints -------------------------------------------
    # REDIS_URL has NO default: it is required. Missing it is a fatal misconfig,
    # so we want the ValidationError, not a silent fallback to localhost.
    redis_url: str = Field(..., description="Redis connection URL, e.g. redis://localhost:6379/0")
    database_url: str = Field(..., description="Postgres SQLAlchemy URL for persistence")
    mlflow_tracking_uri: str = Field(
        "http://localhost:5000",
        description="MLflow tracking server / store URI for model loading",
    )

    # --- Model selection -----------------------------------------------------
    model_name: str = Field("fraudguard", description="Registered model name in MLflow")
    model_version: str = Field(
        "latest",
        description="MLflow model version or stage ('latest', '3', 'Production', ...)",
    )
    # Optional explicit model URI / local path. When set, it is tried FIRST, bypassing
    # registry/run resolution. Handy in containers where the stored artifact_uri is an
    # absolute host path that doesn't resolve (point this at the mounted model dir).
    model_uri: str | None = Field(
        default=None, description="Explicit model URI or local path override"
    )
    # When true, load the mounted local mlruns model FIRST, before the MLflow registry/run
    # candidates (which make network calls to the tracking server). Set true in containers
    # so startup loads immediately and never blocks on the MLflow server booting — the
    # registry/run calls otherwise hit a ~90s urllib3 retry storm before falling through.
    # Leave false for a registry-backed prod deployment (registry-first).
    prefer_local_model: bool = Field(
        False, description="Prefer the mounted local model over MLflow registry/run at load"
    )

    # --- Decision policy -----------------------------------------------------
    # Probability -> action. Below review_threshold: APPROVE. Between the two:
    # REVIEW (manual queue). At/above decline_threshold: DECLINE. Tunable per risk
    # appetite without a code change — this is a business lever, so it lives in config.
    review_threshold: float = Field(0.30, ge=0.0, le=1.0)
    decline_threshold: float = Field(0.70, ge=0.0, le=1.0)

    # --- Service knobs -------------------------------------------------------
    app_env: str = Field("development", description="development | staging | production")
    log_level: str = Field("INFO")

    # Latency SLO for alerting on the score hot path. SHAP runs inline (see
    # app/core/model.py); if the score_latency_seconds p95 exceeds this for a sustained
    # window, page on-call / consider moving SHAP off the hot path. Monitoring threshold
    # only — the service does not enforce it.
    shap_latency_slo_ms: int = Field(50, ge=1, description="Alert if /score p95 exceeds this")

    # --- Auth / JWT (Phase 3 admin) -----------------------------------------
    # HS256 (symmetric) is fine for a single backend. In prod, override the secret via
    # env (JWT_SECRET_KEY) and consider RS256 + an IdP (Okta/Auth0). The dev default is
    # intentionally static so tokens survive restarts locally — NEVER ship it.
    jwt_secret_key: str = Field(
        "dev-only-insecure-change-me", description="HMAC secret for signing JWTs"
    )
    jwt_algorithm: str = Field("HS256")
    jwt_expiry_hours: int = Field(24, ge=1)

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> "Settings":
        if self.review_threshold >= self.decline_threshold:
            raise ValueError(
                f"review_threshold ({self.review_threshold}) must be < "
                f"decline_threshold ({self.decline_threshold})"
            )
        return self

    # NOTE: the decision POLICY (prob -> APPROVE/REVIEW/DECLINE) lives in
    # app.core.decision.DecisionEngine, which reads these thresholds. Config owns the
    # values; the engine owns the logic. Build it with DecisionEngine.from_settings().


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings singleton (built & validated on first call).

    Call this at app startup to fail fast. In tests, clear the cache first:
        get_settings.cache_clear()
    """
    return Settings()
