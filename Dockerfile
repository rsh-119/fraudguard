# FraudGuard API image. Also reused (different command) to run the MLflow UI in compose.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1: required by xgboost's wheel. curl: for the container HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install deps first for layer caching (only re-runs when requirements change).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App + shared spine. Raw CSVs / venv / mlruns are excluded via .dockerignore;
# mlruns + mlflow.db are mounted at runtime (see docker-compose.yml).
COPY app ./app
COPY ml ./ml
COPY ui ./ui

# Run as non-root.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=40s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
