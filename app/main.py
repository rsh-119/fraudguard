"""
app/main.py — FastAPI app factory + lifecycle. Single point of startup/shutdown.

Startup is FAIL-FAST: if Redis is unreachable or the model won't load, we raise and the
process exits rather than limping along answering /score with 5xx. Postgres is the one
soft dependency — the audit trail is best-effort, so we log and continue if it's not up
yet (it comes online with docker-compose in Tier 4).

Note on config: this project uses lazy get_settings() with lowercase fields (the Tier 1
fail-fast/testability decision), so we read get_settings().redis_url, not settings.REDIS_URL.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    admin_analytics,
    admin_auth,
    admin_feedback,
    admin_review,
    score,
)
from app.config import get_settings
from app.core.decision import DecisionEngine
from app.logging import configure_logging, get_logger
from app.metrics import render_latest

logger = get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown for the app (modern replacement for @app.on_event).

    Startup is FAIL-FAST: raising here aborts boot before we accept traffic. Everything
    up to `yield` runs at startup; everything after runs at shutdown.
    """
    # ----- startup -----
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting FraudGuard...")

    # --- Redis (hard dependency): connect + ping, fail fast on error ---
    import redis

    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:  # noqa: BLE001
        logger.error("Redis ping failed at startup", extra={"error": str(exc)})
        raise RuntimeError(f"Redis unavailable at {settings.redis_url}") from exc
    app.state.redis = client

    # --- Model (hard dependency): load once, fail fast on error ---
    from app.core.model import FraudModel

    app.state.model = FraudModel()  # loads from MLflow (registry -> latest run)

    # --- Decision engine (from config thresholds) ---
    app.state.decision = DecisionEngine.from_settings(settings)

    # --- Postgres (soft dependency): best-effort schema init ---
    try:
        from app.db import init_db

        init_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning("DB init skipped (Postgres not ready?)", extra={"error": str(exc)})

    logger.info(
        "FraudGuard ready",
        extra={"model_version": app.state.model.version, "redis": "OK"},
    )

    yield

    # ----- shutdown -----
    client = getattr(app.state, "redis", None)
    if client is not None:
        client.close()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    app = FastAPI(
        title="FraudGuard",
        description="Real-time fraud detection API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # dev only — lock down per-environment in production
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        version = getattr(getattr(app.state, "model", None), "version", get_settings().model_version)
        return {"status": "ok", "model_version": version}

    @app.get("/metrics")
    def metrics() -> Response:
        # Real Prometheus exposition (built in Tier 1) rather than a placeholder dict.
        payload, content_type = render_latest()
        return Response(content=payload, media_type=content_type)

    @app.get("/admin/health")
    def admin_health() -> dict:
        # Open (no auth) — quick liveness check for the admin surface.
        return {"status": "ok"}

    app.include_router(score.router)
    app.include_router(admin_auth.router)       # /admin/auth/{register,login}
    app.include_router(admin_review.router)     # /admin/review/*
    app.include_router(admin_feedback.router)   # /admin/feedback/*
    app.include_router(admin_analytics.router)  # /admin/analytics/*
    logger.info("Admin endpoints ready")

    # --- Static UI console (same-origin at /ui, so it needs no CORS; "/" redirects there) ---
    import os

    ui_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ui")
    if os.path.isdir(ui_dir):
        from fastapi.responses import RedirectResponse
        from fastapi.staticfiles import StaticFiles

        app.mount("/ui", StaticFiles(directory=ui_dir, html=True), name="ui")

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse(url="/ui/")

        logger.info("UI console mounted at /ui")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, workers=1)
