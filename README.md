# FraudGuard

Real-time credit-card fraud detection built around one principle: **train/serve parity**.
The exact same feature-computation code (`ml/features.py`, "the spine") runs both offline
(to train the model) and online (to score live transactions), so training and serving
features can never silently diverge.

- **Phase 1 — Offline ML:** XGBoost on the Sparkov dataset, 13 engineered features, temporal
  split, MLflow tracking. Test PR-AUC ≈ 0.66, recall@1%FPR ≈ 0.83.
- **Phase 2 — Serving:** FastAPI scoring API (`POST /score`, ~5 ms hot path) with a Redis
  online feature store, Postgres audit trail, and Prometheus metrics.
- **Phase 3 — Analyst admin:** JWT-authenticated `/admin/*` API — review queue, feedback
  labeling, and ops analytics.
- **Web console:** a single-page dashboard served by the API at `/ui` — score transactions,
  watch live traffic stream through the model, triage the review queue, and view analytics.

![FraudGuard console](docs/console.png)

## Architecture at a glance

```
POST /score ──▶ Redis (feature history) ──▶ ml/features.py (the spine) ──▶ XGBoost + SHAP
                                                                              │
                                        decision (APPROVE / REVIEW / DECLINE) ◀┘
                     (Redis write-back + Postgres audit happen off the hot path)
```

## Prerequisites

- **Docker** + Docker Compose (the simplest way to run the full stack)
- **Python 3.13** + a virtualenv (only needed to train the model or run tests)

## Getting started

### 1. Clone

```bash
git clone https://github.com/rsh-119/fraudguard.git
cd fraudguard
```

### 2. Get the dataset

The raw CSVs are **not** in the repo (they're large, and the [Sparkov synthetic dataset](https://github.com/namebrandon/Sparkov_Data_Generation)
is public). Download `fraudTrain.csv` and `fraudTest.csv` and place them here:

```
ml/data/raw/fraudTrain.csv
ml/data/raw/fraudTest.csv
```

### 3. Train the model

The trained model (`mlruns/`) is also not in the repo — produce it once:

```bash
python -m venv venv
venv\Scripts\activate.bat          # Windows (cmd)  ·  source venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python ml/train.py                 # writes the model to mlruns/ + reference_dist.json
```

### 4. Run the full stack

```bash
docker compose up -d --build
```

Give it ~60–90 s to load the model, then confirm it's healthy:

```bash
docker compose ps                  # api should read "healthy"
curl http://localhost:8000/health
```

Services: **Console** http://localhost:8000/ui/ · **API** http://localhost:8000 · **API docs** http://localhost:8000/docs · **MLflow UI** http://localhost:5000 · Postgres :5432 · Redis :6379

Stop it with `docker compose down` (add `-v` to also drop the Postgres volume).

> **Port already allocated?** If `:8000` or `:5432` is taken by another local project, either
> stop that project or add a `docker-compose.override.yml` remapping the published ports
> (e.g. `8001:8000`, `5433:5432`) — the containers talk over the internal network, so
> `DATABASE_URL`/`REDIS_URL` don't change.

## Web console

The friendliest way to explore everything — open **http://localhost:8000/ui/** in a browser
(the root `/` redirects there). It's a single self-contained page served by the API itself
(no build step, no CORS), with six tabs:

- **Overview** — what the console does, with links into each section.
- **Score** — submit one transaction and see the decision, fraud score, and top SHAP reasons.
- **Live** — stream synthetic traffic through the real `/score` at 2–20 txns/sec and watch
  decisions, throughput, and latency update in real time.
- **Review Queue** — the riskiest flagged transactions (PII-masked); mark reviewed, label
  fraud/legit. *(sign-in required)*
- **Analytics** — flagged rate by merchant and hour, card activity, model metrics. *(sign-in)*
- **Account** — analyst register/login and API-host configuration.

To use the sign-in tabs: **Account → Register → Log in** (any email + an 8-char password).

## Using the API

Interactive docs (Swagger UI): **http://localhost:8000/docs**

**Score a transaction** (raw fields only — the server computes all features):

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "card_id": "card_A", "amount": 250, "merchant": "Store",
  "lat": 40.71, "lon": -74.00, "ts": "2026-07-16T22:00:00Z"
}'
```

Response: `{ transaction_id, fraud_score, decision, top_features, model_version, latency_ms }`
where `decision` is `APPROVE` (< 0.30), `REVIEW` (0.30–0.70), or `DECLINE` (≥ 0.70), and
`top_features` are the top-5 SHAP contributions.

**Analyst admin flow** (all `/admin/*` routes require a Bearer token):

```bash
# register (dev only) → login → use the token
curl -X POST http://localhost:8000/admin/auth/register -H "Content-Type: application/json" \
  -d '{"email":"analyst@example.com","password":"supersecret1"}'
TOKEN=$(curl -s -X POST http://localhost:8000/admin/auth/login -H "Content-Type: application/json" \
  -d '{"email":"analyst@example.com","password":"supersecret1"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

curl http://localhost:8000/admin/review/pending -H "Authorization: Bearer $TOKEN"
```

Other admin endpoints: `POST /admin/feedback/{txn_id}` (label fraud/legit),
`GET /admin/analytics/{fraud-by-merchant,fraud-by-hour,card-activity,model-performance}`.

## Development

```bash
pytest -q                          # 50 tests (parity, API, auth, admin workflow, ...)
python ml/train.py                 # retrain and re-log to MLflow
mlflow ui                          # browse experiments (uses mlflow.db / mlruns/)
```

The parity guarantee is enforced by `tests/test_parity.py`, which feeds the same
transactions through the offline and online feature paths and asserts identical vectors.

## Configuration

All config is environment-driven (`app/config.py`, pydantic-settings). Key vars:
`REDIS_URL`, `DATABASE_URL` (both required), `MLFLOW_TRACKING_URI`, `REVIEW_THRESHOLD`,
`DECLINE_THRESHOLD`, `JWT_SECRET_KEY`, `PREFER_LOCAL_MODEL`. See `.env.example` and
`docs/ARCHITECTURE.md`.
