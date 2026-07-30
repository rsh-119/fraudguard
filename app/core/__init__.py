"""Core domain logic: feature store, model, decision engine.

Kept separate from the API/config layer so the hot-path building blocks
(app.core.feature_store, app.core.model, app.core.decision) can be imported and
tested without FastAPI.
"""
