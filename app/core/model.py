"""
app/core/model.py — model loading + prediction + SHAP explanation.

Responsibilities:
  - Load the trained XGBoost model from MLflow (registry if available, else the latest
    run's logged model — see _resolve_model_uri).
  - Score a feature dict -> fraud probability, always ordering inputs by FEATURE_ORDER so
    the model receives columns exactly as trained.
  - Produce the top-5 SHAP contributions so every decision is explainable.

Design decisions:
  - SHAP on the hot path via shap.TreeExplainer. For tree models this is fast (exact, no
    sampling) and gives per-feature contributions toward the fraud log-odds. If profiling
    later shows it threatens the 100ms budget, predict() returns the explanations SEPARATELY
    from the probability, so moving them to an async computation is a localised change.

  ⚠️ SHAP latency trade-off (measured 2026-07-31):
    TreeExplainer is built ONCE at startup (expensive) so per-request explanation is cheap.
    Steady state is well inside the SLO: p50 ≈ 5 ms, p95 ≈ 10 ms. BUT the SHAP value
    computation runs on the hot path, and under a *cold-start burst* — many concurrent
    requests while the after-response persistence threads are also running — tail latency
    (p99) can transiently spike to ~100–300 ms due to GIL contention between the scoring
    thread and those background threads. Acceptable for now.
    Monitoring: the score_latency_seconds histogram (app/metrics.py) already tracks this;
    alert if p95 exceeds settings.shap_latency_slo_ms (default 50 ms) for a sustained window.
    Phase 4 mitigation if it bites: move explain() off the hot path (return the probability
    immediately, compute SHAP in the after-response thread and attach it to the audit row).
  - FraudModel() auto-loads from MLflow (matches the simple call site), but the estimator can
    be injected (FraudModel(model=...)) so prediction/SHAP logic is unit-testable with a tiny
    inline model and no MLflow/infra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.features import FEATURE_ORDER, features_to_vector


@dataclass
class FeatureContribution:
    feature: str
    value: float          # the feature's value for this txn
    contribution: float   # signed SHAP value (toward fraud log-odds)


@dataclass
class ScoreResult:
    fraud_probability: float
    explanations: list[FeatureContribution]   # top-5 by |contribution|


class FraudModel:
    """Wraps a fitted tree model with prediction and SHAP explanation."""

    def __init__(
        self,
        model: Any = None,
        version: str | None = None,
        explainer: Any = None,
        settings: Any = None,
    ):
        # Default path: no model injected -> load from MLflow.
        if model is None:
            model, version = _load_from_mlflow(settings)
        self.model = model
        self.version = version or "unknown"
        # Lazy import so importing this module doesn't require shap unless used.
        if explainer is None:
            import shap
            explainer = shap.TreeExplainer(model)
        self._explainer = explainer

    def predict_proba(self, features: dict[str, float]) -> float:
        vector = features_to_vector(features)          # enforces FEATURE_ORDER
        X = np.asarray([vector], dtype=float)
        return float(self.model.predict_proba(X)[0, 1])

    def explain(self, features: dict[str, float], top_k: int = 5) -> list[FeatureContribution]:
        vector = features_to_vector(features)
        X = np.asarray([vector], dtype=float)
        shap_row = np.asarray(self._explainer.shap_values(X))
        # Binary XGBoost -> shape (1, n_features); squeeze to the single row.
        shap_row = shap_row.reshape(-1)[: len(FEATURE_ORDER)] if shap_row.ndim > 1 else shap_row
        contribs = [
            FeatureContribution(feature=name, value=float(vector[i]), contribution=float(shap_row[i]))
            for i, name in enumerate(FEATURE_ORDER)
        ]
        contribs.sort(key=lambda c: abs(c.contribution), reverse=True)
        return contribs[:top_k]

    def predict(
        self, features: dict[str, float], top_k: int = 5
    ) -> tuple[float, list[FeatureContribution]]:
        """Return (fraud_probability, top-k feature contributions). Hot-path entry point."""
        return self.predict_proba(features), self.explain(features, top_k=top_k)

    def score(self, features: dict[str, float], top_k: int = 5) -> ScoreResult:
        prob, contribs = self.predict(features, top_k=top_k)
        return ScoreResult(fraud_probability=prob, explanations=contribs)


def _load_from_mlflow(settings: Any = None) -> tuple[Any, str]:
    """Load (model, version_tag) by trying candidate sources in order until one loads.

    Order: explicit model_uri -> registry -> latest run -> local mlruns dir. The local-dir
    fallback matters in containers: the stored run artifact_uri is often an absolute HOST
    path that doesn't exist in the image, but the model files themselves are mounted, and
    load_model() reads them relative to a local directory regardless of that stale path.
    """
    import mlflow
    import mlflow.sklearn
    from app.config import get_settings

    settings = settings or get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    errors = []
    for uri, version in _candidate_model_uris(settings):
        try:
            return mlflow.sklearn.load_model(uri), version
        except Exception as exc:  # noqa: BLE001 — try the next candidate
            errors.append(f"{uri} -> {exc.__class__.__name__}: {exc}")
    raise RuntimeError(
        "Could not load a model from any source. Tried:\n  " + "\n  ".join(errors or ["<none>"])
    )


def _candidate_model_uris(settings: Any):
    """Yield (uri, version_tag) candidates in load-preference order.

    Order: explicit override, then either [local, remote] or [remote, local] depending on
    settings.prefer_local_model. The REMOTE group (MLflow registry + latest run) makes
    network calls to the tracking server; the LOCAL group reads the mounted mlruns dir with
    no network. Containers set prefer_local_model=True so startup loads the mounted model
    immediately and never blocks on the MLflow server booting — otherwise the registry/run
    calls hit a ~90s urllib3 retry storm before falling through. A registry-backed prod
    deployment leaves it False for registry-first behaviour.
    """
    # 1) explicit override — always tried first when set
    if getattr(settings, "model_uri", None):
        yield settings.model_uri, f"uri:{settings.model_uri}"

    if getattr(settings, "prefer_local_model", False):
        yield from _local_model_candidates()
        yield from _remote_model_candidates(settings)
    else:
        yield from _remote_model_candidates(settings)
        yield from _local_model_candidates()


def _remote_model_candidates(settings: Any):
    """MLflow registry then latest-run candidates. Both make NETWORK calls to the tracking
    server, so a prefer-local container skips this group entirely."""
    # model registry (proper prod path once a model is registered)
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        if client.search_model_versions(f"name = '{settings.model_name}'"):
            yield (
                f"models:/{settings.model_name}/{settings.model_version}",
                settings.model_version,
            )
    except Exception:
        pass

    # latest run's logged model
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        exp = client.get_experiment_by_name("fraudguard_offline")
        if exp is not None:
            runs = client.search_runs(
                [exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1
            )
            if runs:
                run_id = runs[0].info.run_id
                yield f"runs:/{run_id}/model", f"run:{run_id[:8]}"
    except Exception:
        pass


def _local_model_candidates():
    """Local filesystem fallback (mounted mlruns) — container-safe, no network."""
    local = _latest_local_model_dir()
    if local is not None:
        yield str(local), f"local:{local.parent.name}"


def _latest_local_model_dir(root: str = "mlruns"):
    """Newest local logged-model artifacts dir containing an MLmodel, or None."""
    from pathlib import Path

    base = Path(root)
    candidates = [
        p for p in list(base.glob("*/models/*/artifacts")) + list(base.glob("models/*/artifacts"))
        if (p / "MLmodel").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)
