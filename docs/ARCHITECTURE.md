# FraudGuard — Architecture (Phase 2: Real-Time Scoring API)

> Status: this document was reconstructed on 2026-07-24 from the Phase 2 requirements,
> because no `docs/ARCHITECTURE.md` existed in the repo yet. It is the spec of record for
> Phase 2. Update it when the design changes — code and this doc must not drift.

## 1. Purpose

Serve real-time fraud decisions: a raw transaction in, an APPROVE / REVIEW / DECLINE
decision out, in **under 100ms p99**, with an explanation and a full audit trail.

## 2. Non-negotiable principles

1. **Feature parity (zero train/serve skew).** Online scoring and offline training both
   compute features through the *same* `ml/features.py`. The online path's only job is to
   assemble a `CardState` from Redis (mirroring how `ml/train.py` assembles it from history)
   and call `compute_features()`. No feature math is ever re-implemented in the API.
2. **Hot path is lean.** Only what the decision needs runs before we respond: feature
   assembly → predict → decide. Persistence, feedback, and heavy logging happen off the
   hot path (async / fire-and-forget).
3. **Dependencies are liabilities.** Every dependency is already in `requirements.txt` and
   justified. No new dependency without a written reason. No heavy ORM on the hot path.
4. **Observability on day one.** Structured logs + Prometheus metrics ship with v1, not
   after the first incident.

## 3. Request flow (`POST /score`)

```
raw txn JSON
  │  (1) validate  -> pydantic Transaction (raw fields only)
  ▼
FeatureStore.assemble_state(card_id)          Redis: ZSET velocity windows + HASH state
  │  (2) build CardState  (mirror ml/train.py build_card_state)
  ▼
compute_features(txn, state)                  ml/features.py  <-- SINGLE SOURCE OF TRUTH
  ▼
model.predict_proba(vector)                   XGBoost loaded from MLflow
  ▼
settings.decide(prob) -> APPROVE|REVIEW|DECLINE
  ▼
SHAP top-5 contributions
  │  (3) respond  (< 100ms)
  ▼
ScoreResponse ──► client
  │
  └─(async, off hot path)─► FeatureStore.record(txn)   (ZADD/HSET pipeline)
                            Postgres persist txn + decision
```

## 4. Components & build order

### Tier 1 — Foundation  ✅ DONE (2026-07-24)
| Module | Responsibility | Dep |
|---|---|---|
| `app/config.py` | Typed, validated config; fail-fast; decision policy | pydantic-settings |
| `app/logging.py` | JSON logs, request_id contextvar, PII scrubbing helpers | stdlib |
| `app/metrics.py` | `score_requests_total`, `score_latency_seconds`, `feature_store_cache_size` | prometheus-client |

Tests: `tests/` with `conftest.py` injecting test config (no live infra needed).

### Tier 2 — Feature store & model  ✅ DONE (2026-07-24)
| Module | Responsibility | Dep |
|---|---|---|
| `app/core/feature_store.py` | `FeatureStore.get_features(txn)` / `assemble_state` / `record`. ZSET (`ZADD`/`ZRANGE`/`ZREMRANGEBYSCORE` = O(log n)) + HASH for running sum/count & last-txn state. Pipelined writes, TTL eviction. | redis |
| `app/core/model.py` | `FraudModel()` auto-loads XGBoost from MLflow (registry → latest-run fallback); `predict(features) -> (score, top5)`; SHAP via `TreeExplainer` | mlflow, xgboost, shap |
| `app/core/decision.py` | `DecisionEngine.decide(prob) -> APPROVE/REVIEW/DECLINE`; thresholds from config via `from_settings()` | stdlib |

**Verified:** train/serve **parity test** (`tests/test_parity.py`) proves online features ==
offline `build_training_frame` output byte-for-byte. Real model loads from the local MLflow
store (`runs:/13b5ebda…/model`) and scores end-to-end with SHAP. No registered model yet →
loader falls back to latest run; registering the model is the proper prod path (Tier 3/ops).
No new dependencies added. 22 tests passing.

### Tier 3 — API & persistence  ✅ DONE (2026-07-24)
| Module | Responsibility | Dep |
|---|---|---|
| `app/schemas/transaction.py` | `ScoreRequest` (raw fields only; `country` optional→`"US"`, 2-char when given), `ScoreResponse`, `Decision` enum; `.to_transaction()` (naive ts→UTC) | pydantic |
| `app/api/score.py` | `POST /score` hot path: READ(Redis)→COMPUTE(spine)→PREDICT→DECIDE→RETURN. Redis write-back + Postgres audit run AFTER response via `asyncio.to_thread`. Redis down→503, model err→500, bad input→422. | fastapi, redis |
| `app/main.py` | App factory + fail-fast startup (Redis ping + model load; Postgres soft), CORS, `/health`, `/metrics` (real Prometheus), shutdown | fastapi, uvicorn, redis |
| `app/db.py` | SQLAlchemy **Core** (no ORM): `transactions`+`decisions` tables, lazy engine, `init_db` | sqlalchemy, psycopg2 |
| `app/deps.py` | DI reading startup singletons off `app.state` (`get_redis`/`get_model`/`get_decision_engine`/`get_db`) | fastapi |
| `app/logging.py::log_request` | one structured line/request: hashed card, score, decision, latency, model_version | stdlib |

**Verified:** `/score` returns HTTP 200 in ~5ms (TestClient + fake Redis + inline model), 36
tests passing. Live run needs Redis+Postgres+MLflow → Tier 4 docker-compose. Reconciliations
vs. the original spec: config uses lazy `get_settings()`/lowercase fields (not `settings.REDIS_URL`);
background persist owns its own connection (a `Depends` session is closed post-response);
`country` kept optional (prior product decision); real Prometheus `/metrics` instead of placeholder.
| `app/db.py` | SQLAlchemy Core (not ORM) tables: transactions, decisions, feedback; async writes | sqlalchemy, psycopg2 |
| `app/main.py` | FastAPI app: `/score`, `/health`, `/metrics`; wires everything; `@instrument_score` | fastapi, uvicorn |

### Tier 4 — Packaging  ✅ DONE (2026-07-24)
`Dockerfile` (python:3.13-slim + libgomp1, non-root, healthcheck) + `docker-compose.yml`:
Redis + Postgres + MLflow UI + API, one `docker compose up -d --build`.
- API loads the model from the **mounted `mlruns/` via the local-dir fallback** (the stored
  artifact_uri is an absolute host path that doesn't resolve in-container), so /score does
  not depend on the MLflow server being up.
- `skops` (needed to deserialize the model) arrives transitively via `mlflow` — no req change.
- Not runnable in this dev env (no Docker daemon here); YAML validated, entrypoint import-checked.

## 5. Redis feature store schema

Per card `c`:
- `vel:{c}:1m`, `vel:{c}:1h`, `vel:{c}:24h` — **ZSET**, member = txn id, score = unix ts.
  Velocity = `ZCARD` after trimming old members with `ZREMRANGEBYSCORE 0 (now-window)`.
- `amt:{c}:1h` — ZSET (score = ts) or list for `amount_sum_1h` / `distinct_merchants_1h`.
- `state:{c}` — **HASH**: `card_avg_amount`, `count`, `sum`, `last_ts`, `last_lat`,
  `last_lon`, `last_country`. Drives `amount_vs_card_avg`, geo, time-since-last.
- TTLs on window keys so idle cards evict themselves (bounded memory).

Reads use a single `MULTI`/pipeline; writes (on record) use a pipeline too.

## 6. Decision policy

`prob < REVIEW_THRESHOLD` → APPROVE · `[REVIEW, DECLINE)` → REVIEW · `>= DECLINE` → DECLINE.
Thresholds are config (business lever), defined once in `Settings.decide()`.

## 7. SLOs & metrics

- Latency: p99 `/score` < 100ms. Tracked by `score_latency_seconds` (buckets around 100ms).
- Throughput/outcomes: `score_requests_total{decision}`.
- Capacity: `feature_store_cache_size`.

## 8. Explainability

Each response carries the **top-5 SHAP contributions** (feature name + signed impact) so a
reviewer can see *why* a txn was flagged. Computed on the hot path; if SHAP proves too slow
for the 100ms budget it moves async and the response references it by request_id.

## 9. Open decisions (to confirm)

- MLflow model **loading**: by registered name+version vs. by run/artifact path.
- SHAP on hot path vs. async (pending latency measurement).
- Async persistence mechanism: FastAPI `BackgroundTasks` (v1, simple) vs. Celery (Phase 3).
