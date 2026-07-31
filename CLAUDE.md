# FraudGuard — Codebase Knowledge Base

> Auto-loaded every session. Keep this up to date as the project evolves.
> Last updated: 2026-07-31

## What this project is

FraudGuard is a **real-time credit-card fraud detection system** built around a
single guiding principle: **train/serve parity**. The exact same feature-computation
code (`ml/features.py`, "the spine") is used both offline (to train the model) and
online (to score live transactions), so training and serving features can never
silently diverge.

The project is planned in phases (see roadmap below). **Phases 1–3 are built**:
Phase 1 (offline XGBoost training), Phase 2 (FastAPI/Redis/Postgres serving stack),
and Phase 3 (the analyst admin subsystem — JWT auth, review queue, feedback labeling,
ops analytics). The full test suite is **50 tests, all passing** (`python -m pytest`).
Phase 4 (feedback-driven retraining) is the next planned work.

## Repository layout

```
fraudguard/
├── ml/                          # ── Phase 1: offline ML ──
│   ├── features.py          # THE SPINE — single source of truth for features
│   ├── train.py             # Phase 1 training pipeline (XGBoost + MLflow)
│   ├── reference_dist.json  # Feature distribution of legit txns (for PSI drift monitoring)
│   ├── data/
│   │   ├── prepare.py       # Load + clean raw Sparkov CSV
│   │   └── raw/
│   │       ├── fraudTrain.csv   # 1,296,675 rows
│   │       └── fraudTest.csv    # 555,719 rows  (train.py currently trains on THIS)
│   └── __init__.py
├── app/                         # ── Phases 2–3: serving + admin ──
│   ├── main.py              # FastAPI factory + fail-fast startup, /health, /metrics
│   ├── config.py            # pydantic-settings Settings (lazy lru_cache singleton)
│   ├── db.py                # SQLAlchemy Core tables + engine (transactions, decisions,
│   │                        #   users, feedback) — no ORM
│   ├── deps.py              # FastAPI deps: get_redis/get_model/get_decision_engine, get_conn
│   ├── logging.py           # JSON logging, request_id contextvar, PII helpers (hash/bucket)
│   ├── metrics.py           # Prometheus series (score_requests_total, latency, cache_size)
│   ├── core/
│   │   ├── feature_store.py # ONLINE half of the spine — assembles CardState from Redis
│   │   ├── model.py         # FraudModel: MLflow load + SHAP top-5, predict()->(score,top5)
│   │   ├── decision.py      # DecisionEngine: prob -> APPROVE/REVIEW/DECLINE
│   │   └── auth.py          # JWT mint/verify + get_current_user dependency (Phase 3)
│   ├── api/
│   │   ├── score.py         # POST /score hot path (<100ms); write-back/audit off hot path
│   │   ├── admin_auth.py    # POST /admin/auth/{register,login}
│   │   ├── admin_review.py  # /admin/review/{pending,stats,{id}/reviewed} (PII-masked)
│   │   ├── admin_feedback.py# /admin/feedback/{id}, /admin/feedback/stats
│   │   └── admin_analytics.py # /admin/analytics/{fraud-by-merchant,-hour,card-activity,...}
│   ├── crud/                # SQL for users / review / feedback / analytics
│   └── schemas/             # pydantic contracts: transaction.py (score), admin.py
├── tests/                       # 50 tests, all passing (pytest)
│   ├── test_parity.py       # guards train/serve parity (offline vs online feature vectors)
│   ├── conftest.py, fakes.py# `settings`/`admin_env` fixtures, FakeRedis
│   └── test_{api,auth,admin_*,decision,model,config,logging,metrics,schemas}.py
├── notebooks/
│   └── preprocessing.ipynb  # EDA / preprocessing exploration
├── Dockerfile, docker-compose.yml, .env.example, .dockerignore  # Phase 2 Tier 4
├── docs/ARCHITECTURE.md     # serving spec
├── mlruns/                  # MLflow file-based artifact store (trained model lives here)
├── mlflow.db                # MLflow SQLite backend (params, metrics, run metadata)
├── requirements.txt         # Deps for ALL phases
└── venv/                    # Local virtualenv (Python 3.13)
```

## The feature spine (`ml/features.py`) — most important file

Defines **13 features** in a canonical `FEATURE_ORDER`. The model is trained on
exactly these, in this order; both offline and online paths must produce a vector
in this order.

| Feature | Meaning |
|---|---|
| `amount` | Transaction amount |
| `velocity_1m` | # txns on card in last 1 minute |
| `velocity_1h` | # txns on card in last 1 hour |
| `velocity_24h` | # txns on card in last 24 hours |
| `amount_sum_1h` | Sum of amounts in last hour |
| `amount_vs_card_avg` | Current amount ÷ card's historical avg (1.0 if unknown) |
| `distinct_merchants_1h` | # distinct merchants in last hour |
| `seconds_since_last_txn` | Time since previous txn (86400 sentinel if first) |
| `geo_distance_from_last` | Haversine km from previous txn location |
| `speed_kmh` | Implied travel speed (impossible-travel signal) |
| `is_new_country` | 1 if country differs from previous txn |
| `hour_of_day` | 0–23 |
| `day_of_week` | Mon=0 … Sun=6 |

Key design:
- `Transaction` dataclass = **raw** fields a payment processor sends (no precomputed features).
- `CardState` dataclass = summary of a card's recent history, **assembled by the caller**
  (offline: from prior CSV rows; online: from Redis).
- `compute_features(txn, state)` is pure math — knows nothing about pandas or Redis.
- `features_to_vector()` enforces `FEATURE_ORDER`.
- **Rule: to add/change a feature, edit `FEATURE_ORDER` + `compute_features` here ONLY.**

## Data (`ml/data/prepare.py`)

- Source: **Sparkov** synthetic fraud dataset (all US transactions; `state` is mapped to `country`).
- `load_and_prepare(csv_path)`: parses `trans_date_trans_time` → UTC `ts`, **sorts by
  timestamp ascending** (critical — velocity/geo features require time order),
  casts `cc_num` → string `card_id`, keeps
  `[ts, card_id, amt, merchant, category, lat, long, country, is_fraud]`.
- Fraud is highly imbalanced: train fraud rate **0.5789%** (~172:1), test **0.3860%**.
  `scale_pos_weight` is computed from the train split at run time (≈171.8), not hardcoded.

## Training (`ml/train.py`)

Pipeline: load/prepare BOTH splits → build features for train, then for test
**seeded with train history** (shared `state_store`) → XGBoost → evaluate on the
future period → log to MLflow + save `reference_dist.json`.

- **Temporal split** (fixed 2026-07-24): train on `fraudTrain.csv` (2019→2020-06),
  evaluate on `fraudTest.csv` (2020-06→2020-12). No random shuffle — matches the
  causal feature engineering and avoids card-identity leakage.
- **Model**: `XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05,
  subsample=0.8, colsample_bytree=0.8, scale_pos_weight=<computed>, random_state=42)`.
  `scale_pos_weight` is computed from train imbalance (currently **171.8** = 1,289,169/7,506).
- **Efficient feature build**: `build_training_frame(df, state_store)` uses a pruned
  24h `deque` + running sum/count per card (O(window), not O(all history)). Identical
  math to a full scan. `state_store` is mutated in place and threaded train→test.
- **Metrics are fraud-appropriate, never accuracy**: PR-AUC (primary), recall@1% FPR,
  precision@top-{100,500,1000}.
- **Latest results (temporal, honest)** — TEST: PR-AUC **0.6625**, recall@1%FPR **0.8308**,
  P@100 **1.000**, P@500 **0.992**, P@1000 **0.877**. TRAIN: PR-AUC 0.7475 (healthy,
  modest gen. gap). MLflow run `13b5ebda…`.
- MLflow experiment name: `fraudguard_offline`. Model serialized as **skops**
  (`mlruns/1/models/.../artifacts/model.skops`), MLflow 3.14, sklearn 1.9, Python 3.13.2.
- `reference_dist.json` = mean/std/quartiles of each feature **for legit TRAIN txns only**,
  intended for later PSI drift monitoring.

**Geo features** (activated 2026-07-24): `prepare.py` now uses `merch_lat`/`merch_long`
(per-txn merchant location) for `lat`/`long`, so `geo_distance_from_last` and `speed_kmh`
are live. `speed_kmh` discriminates fraud well (fraud mean **962 km/h** vs legit **219 km/h**
— impossible travel), though headline metrics were ~flat since amount/velocity already
capture most of that fraud. `geo_distance_from_last` (~103 km both classes) and
`is_new_country` (still **0** — based on cardholder home `state`, constant per card) carry
little signal. Activating `is_new_country` would need region derived from merchant coords
(reverse geocoding) — out of scope.

## Roadmap / phases (from requirements.txt section headers)

- **Phase 1 — Offline ML** ✅ done + validated (2026-07-24): pandas, numpy, scikit-learn,
  xgboost, shap, mlflow. All 3 modules validated; train.py fixed to a proper temporal split.
- **Phase 2 — Serving** ✅ done: FastAPI + uvicorn + pydantic,
  SQLAlchemy/psycopg2/alembic (Postgres), Redis (online feature store), prometheus-client.
  Spec: `docs/ARCHITECTURE.md`. **Tiers 1–2 done** (zero new deps):
  T1 `app/config.py` / `app/logging.py` / `app/metrics.py`; T2 `app/core/feature_store.py`
  (Redis online caller of the spine — `get_features()`, parity-tested against offline),
  `app/core/model.py` (`FraudModel()` MLflow load + SHAP top-5, `predict()->(score,top5)`),
  `app/core/decision.py` (`DecisionEngine`). Layout: config/logging/metrics at `app/`,
  domain logic under `app/core/`.
  **Tier 3 done** (36 tests): `app/schemas/transaction.py` (`ScoreRequest`/`ScoreResponse`),
  `app/api/score.py` (`POST /score` hot path, ~5ms; write-back + Postgres audit off hot path
  via `asyncio.to_thread`), `app/main.py` (fail-fast startup, `/health`, `/metrics`),
  plus supporting `app/db.py` (SQLAlchemy Core), `app/deps.py`, `log_request`.
  **Tier 4 done**: `Dockerfile` + `docker-compose.yml` (redis, postgres, mlflow, api).
  Model loads in-container from the mounted `mlruns/` via a **prefer-local** path: compose
  sets `PREFER_LOCAL_MODEL=true`, so `app/core/model.py` tries `_local_model_candidates()`
  BEFORE the MLflow registry/run lookups. This is deliberate, not a last-resort fallback —
  without it, startup blocked ~90s on a urllib3 retry storm while the mlflow server booted
  (registry/run make network calls), tripping the api healthcheck to a false "unhealthy".
  Default outside containers is `prefer_local_model=False` (registry-first for prod). The
  local path also sidesteps the stored artifact_uri being an absolute host path that won't
  resolve on Linux. `mlflow` uses its own `:5000/health` check (it reuses the api image, so
  without an explicit check it inherits the Dockerfile's `:8000/health` and never passes).
  Run: `docker compose up -d --build`. **Verified end-to-end on Docker** (2026-07-31): all
  4 services healthy, api ready ~43s, `/score` p50 ~5ms, Postgres `top_features` column is
  real `jsonb`, connection pool bounded. NOTE: host ports 5432/8000 may collide with other
  local projects — publish-remap via a `-f` override if so (internal networking is unaffected).
- **Phase 3 — Analyst admin subsystem** ✅ done: python-jose (JWT) + passlib
  (pbkdf2_sha256 password hashing). Adds an authenticated `/admin/*` surface on top of the
  scoring API, backed by two new Postgres tables (`users`, `feedback`) plus review-tracking
  columns on `transactions` (`reviewed`, `reviewed_at`, `reviewed_by_analyst_id`).
  - **Auth** (`app/core/auth.py`, `app/api/admin_auth.py`): `POST /admin/auth/register`
    (dev-only) + `/login` → stateless HS256 JWT (`sub`=email, `analyst_id`, `iat`/`exp`).
    Login is non-enumerable (same 401 for unknown email vs. bad password). `get_current_user`
    dependency guards every other `/admin/*` route. Secret in `JWT_SECRET_KEY` (dev default
    is insecure — override in prod; consider RS256 + IdP).
  - **Review queue** (`app/api/admin_review.py`, `crud/review.py`): `GET /admin/review/pending`
    (riskiest unreviewed txns, joins `decisions` for `fraud_score DESC`), `/stats`,
    `PATCH /{txn_id}/reviewed` (idempotent). Responses are **PII-masked** — `card_id` hashed,
    `amount` bucketed via the `app/logging.py` helpers.
  - **Feedback labeling** (`app/api/admin_feedback.py`, `crud/feedback.py`): `POST
    /admin/feedback/{txn_id}` records an analyst fraud/legit label (+ notes) — append-only,
    the ground-truth signal Phase 4 will retrain on. `get_feedback_for_retraining()` exists.
  - **Analytics** (`app/api/admin_analytics.py`, `crud/analytics.py`): fraud-by-merchant,
    fraud-by-hour, card-activity, model-performance (latest MLflow metrics). NOTE: "fraud"
    here = the model's **flagged/DECLINE rate**, not confirmed fraud (txns carry no ground
    truth until feedback accumulates). Queries are cross-DB (Postgres + SQLite for tests).
- **Phase 4 — Retraining** (planned): mine `feedback` labels + drift (`reference_dist.json`)
  to retrain. celery (async queue) still unused.
- Testing/tooling: pytest (50 tests, all passing), httpx, locust, ruff, mypy.
  Test infra: `conftest.py` provides a `settings` fixture (primes the real cached
  `get_settings()` via env vars — do NOT monkeypatch the imported symbol, importers hold a
  stale reference) and an `admin_env` fixture (throwaway SQLite for `/admin/*` integration
  tests). `tests/fakes.py` has an in-memory `FakeRedis` used by parity + API tests.

## Known limitations (pre-production)

- **No model registry / versioning yet.** Models carry a source tag (`local:m-<id>` /
  `run:<id>`), not a promoted registry version. Phase 4 adds an MLflow Model Registry with
  version/stage promotion.
- **No canary / gradual rollout.** A new model goes fully live on restart (all-or-nothing);
  no shadow or percentage rollout. Planned for Phase 4.
- **Redis has no auth / TLS** (dev wiring: `redis://…`, no password). Add an ACL + TLS before prod.
- **SHAP runs on the hot path.** p50 ≈ 5 ms / p95 ≈ 10 ms, but a cold-start burst can push
  p99 to ~100–300 ms (GIL contention). Monitored via `score_latency_seconds`; alert if p95 >
  `shap_latency_slo_ms` (default 50). Phase 4 can move SHAP off the hot path if needed.
- **CORS is `*`** and analyst self-registration is open — dev conveniences to lock down per-environment.

## Audit status (senior review, 2026-07-31)

Seven-item production audit — all resolved or deliberately deferred:

- **#1 Connection pool** ✅ `pool_size=10, max_overflow=20, pool_recycle=3600, pool_pre_ping=True`
  (Postgres branch; SQLite skips the pool args its pool class rejects).
- **#2 API healthcheck** ✅ in `docker-compose.yml` (`start_period=90s`, widened from 60s to cover
  the ~50 s cold start). `mlflow` also has its own `:5000/health` check.
- **#3 JSONB** ✅ `top_features = JSON().with_variant(JSONB, "postgresql")` — jsonb on Postgres,
  JSON on SQLite tests.
- **#4 File reorganization** ⏸️ **DEFERRED to Phase 4.** Layout is flat (`app/db.py`, `app/crud/*`,
  `app/api/admin_*.py`) rather than nested (`app/db/{models,session,crud}`, `app/api/admin/*`).
  Functional; naming only.
- **#5 FastAPI lifespan** ✅ `@asynccontextmanager` — no `@app.on_event`.
- **#6 ZRANGE docstring** ✅ `feature_store.py` describes the single ZRANGE read (not ZCOUNT).
- **#7 SHAP latency doc + SLO knob** ✅ `model.py` docstring + `shap_latency_slo_ms` config.

Also fixed in this pass: `/score` log now includes a bucketed `amount_bucket` (PII-safe),
feature-store key TTL raised to 48h, and a `(card_id, created_at DESC)` index added.

## Environment / how to run

- Python 3.13 virtualenv in `venv/`.
- Activate (Windows cmd): `venv\Scripts\activate.bat`  ·  (PowerShell): `venv\Scripts\Activate.ps1`
- Install deps: `pip install -r requirements.txt`
- Train: `python ml/train.py` (run from repo root; it adds parent to `sys.path`).
- View experiments: `mlflow ui` (uses `mlflow.db` / `mlruns/`).

## Conventions & gotchas

- Time order is sacred — never shuffle before building velocity/geo features.
- Divide-by-zero guards: first-ever txn on a card → `amount_vs_card_avg=1.0`,
  `seconds_since_last_txn=86400`, geo/speed = 0.
- Because the dataset is US-only, `is_new_country`/`geo_distance`/`speed_kmh` are ~0
  in `reference_dist.json` — they'll matter more with real multi-region data.
- Keep train and serve feature code identical — the entire architecture depends on it.
