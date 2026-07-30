"""
ml/train.py — Train XGBoost fraud model on Sparkov data.

Pipeline:
  1. Load and prepare BOTH splits (ml/data/prepare.py):
       - fraudTrain.csv  (2019-01-01 .. 2020-06-21)  -> training
       - fraudTest.csv   (2020-06-21 .. 2020-12-31)  -> evaluation
     This is a TEMPORAL split: train on the past, evaluate on the future.
  2. For each txn in time order: build CardState from that card's PRIOR txns.
     Test-set features are seeded with each card's history carried over from
     the training period, so test features are NOT cold-start.
  3. Compute features (ml/features.py) — identical math offline & online.
  4. Train XGBoost with scale_pos_weight (computed from the data) for imbalance.
  5. Evaluate with PR-AUC / recall@FPR on the held-out future period.
  6. Log to MLflow + save reference distribution.
"""

import sys
from pathlib import Path
from collections import deque
import json

# Add parent directory to path so ml imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_curve
)

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

# Import the shared feature module (the spine!)
from ml.features import (
    Transaction, CardState, compute_features, 
    features_to_vector, FEATURE_ORDER
)
from ml.data.prepare import load_and_prepare


def _new_card_acc() -> dict:
    """Per-card running accumulator (streaming-friendly).

    - recent: deque of prior txns within the last 24h (largest window we need),
      pruned as time advances so state assembly is O(window) not O(all history).
    - sum/count: running totals over the card's FULL history -> card_avg_amount.
    - last_*: the card's most recent prior txn (for geo/time deltas & new-country).
    """
    return {
        "recent": deque(),   # items: (ts, amt, merchant, lat, lon)
        "sum": 0.0,
        "count": 0,
        "last_ts": None,
        "last_lat": None,
        "last_lon": None,
        "last_country": None,
    }


def build_card_state(acc: dict, now: float) -> CardState:
    """Assemble a CardState for a txn at time `now` from the card's accumulator.

    Produces exactly the same windows/averages as scanning full history, but only
    walks the pruned 24h deque. `acc` holds ONLY prior txns (state is built before
    the current txn is recorded), so this stays causal.
    """
    st = CardState()

    for (t, amt, merchant, lat, lon) in acc["recent"]:
        delta = now - t
        if delta <= 60:
            st.txn_times_1m.append(t)
        if delta <= 3600:
            st.txn_times_1h.append(t)
            st.amounts_1h.append(amt)
            st.merchants_1h.add(merchant)
        if delta <= 86400:
            st.txn_times_24h.append(t)

    # rolling card average over ALL known prior history
    if acc["count"] > 0:
        st.card_avg_amount = acc["sum"] / acc["count"]

    st.last_ts = acc["last_ts"]
    st.last_lat = acc["last_lat"]
    st.last_lon = acc["last_lon"]
    st.last_country = acc["last_country"]
    return st


def build_training_frame(df: pd.DataFrame, state_store: dict) -> pd.DataFrame:
    """
    Compute features for all transactions in `df`, in time order.

    For each txn: build CardState from the card's PRIOR history (in `state_store`),
    compute features, THEN record the txn into `state_store`.

    `state_store` (card_id -> accumulator) is mutated in place and can be reused:
    pass the store returned from the training pass into the test pass so test-period
    features are seeded with each card's training-period history (no cold start).
    """
    rows = []
    total = len(df)

    for i, row in enumerate(df.itertuples(index=False)):
        if (i + 1) % 100000 == 0:
            print(f"  {i+1:,} / {total:,} txns processed")

        card_id = row.card_id
        ts_float = row.ts.timestamp()

        txn = Transaction(
            card_id=card_id,
            amount=float(row.amt),
            merchant=str(row.merchant),
            lat=float(row.lat),
            lon=float(row.long),
            country=str(row.country),
            ts=row.ts,
        )

        acc = state_store.get(card_id)
        if acc is None:
            acc = _new_card_acc()
            state_store[card_id] = acc

        # prune history older than 24h relative to this txn (time is monotonic)
        recent = acc["recent"]
        while recent and (ts_float - recent[0][0]) > 86400:
            recent.popleft()

        # Build CardState from PRIOR txns only, compute features
        state = build_card_state(acc, ts_float)
        feats = compute_features(txn, state)
        feats["is_fraud"] = int(row.is_fraud)
        rows.append(feats)

        # AFTER computing features, record this txn into the card's accumulator
        recent.append((ts_float, txn.amount, txn.merchant, txn.lat, txn.lon))
        acc["sum"] += txn.amount
        acc["count"] += 1
        acc["last_ts"] = ts_float
        acc["last_lat"] = txn.lat
        acc["last_lon"] = txn.lon
        acc["last_country"] = txn.country

    return pd.DataFrame(rows)


def evaluate_model(y_true, y_pred_proba):
    """Compute fraud-appropriate metrics (never accuracy!)."""
    
    # PR-AUC (primary metric for imbalanced data)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    # Precision-Recall curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    
    # Recall at 1% FPR (fixed false-positive rate)
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    idx_1pct_fpr = np.argmin(np.abs(fpr - 0.01))
    recall_at_1pct_fpr = tpr[idx_1pct_fpr]
    
    # Precision@k: top-k predictions (useful for review queues)
    k_values = [100, 500, 1000]
    precisions_at_k = {}
    for k in k_values:
        if k <= len(y_pred_proba):
            top_k_idx = np.argsort(-y_pred_proba)[:k]
            prec_k = np.mean(y_true.iloc[top_k_idx] if hasattr(y_true, 'iloc') else y_true[top_k_idx])
            precisions_at_k[f"precision_top_{k}"] = prec_k
    
    return {
        "pr_auc": pr_auc,
        "recall_at_1pct_fpr": recall_at_1pct_fpr,
        **precisions_at_k,
    }


def main():
    # =========================================================================
    # 1. LOAD & PREPARE
    # =========================================================================
    print("=" * 70)
    print("PHASE 1: OFFLINE TRAINING")
    print("=" * 70)
    
    raw_dir = Path(__file__).parent / "data" / "raw"
    print("\nTraining split:")
    train_df = load_and_prepare(str(raw_dir / "fraudTrain.csv"))
    print("\nTest split:")
    test_df = load_and_prepare(str(raw_dir / "fraudTest.csv"))

    # =========================================================================
    # 2. BUILD FEATURES (temporal, causal, seeded)
    # =========================================================================
    # A single shared state_store carries each card's history. We build the
    # training frame first (store starts empty), then build the test frame reusing
    # the SAME store so test-period features see the card's training-period history
    # (no cold start) while remaining strictly causal (state built before each txn).
    state_store: dict = {}

    print("\nBuilding TRAIN features...")
    train_feat = build_training_frame(train_df, state_store)
    print(f"  train feature frame: {train_feat.shape}")

    print("\nBuilding TEST features (seeded with train history)...")
    test_feat = build_training_frame(test_df, state_store)
    print(f"  test feature frame:  {test_feat.shape}")

    print("\nTrain feature stats by class:")
    print(train_feat.groupby("is_fraud")[FEATURE_ORDER].mean())

    # =========================================================================
    # 3. ASSEMBLE MATRICES (temporal split — no random shuffle)
    # =========================================================================
    X_train, y_train = train_feat[FEATURE_ORDER], train_feat["is_fraud"]
    X_test, y_test = test_feat[FEATURE_ORDER], test_feat["is_fraud"]
    print(f"\nTrain: {X_train.shape[0]:,} (fraud {y_train.mean():.4%}), "
          f"Test: {X_test.shape[0]:,} (fraud {y_test.mean():.4%})")

    # =========================================================================
    # 4. TRAIN XGBOOST
    # =========================================================================
    print("\nTraining XGBoost...")

    # Imbalance ratio computed from the TRAINING data (neg:pos)
    n_pos = int(y_train.sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)
    print(f"  scale_pos_weight = {n_neg:,}/{n_pos:,} = {scale_pos_weight:.1f}")

    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,  # handle imbalance
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    
    model.fit(X_train, y_train)
    print("Training complete.")
    
    # =========================================================================
    # 5. EVALUATE
    # =========================================================================
    print("\nEvaluating on test set...")
    
    y_pred_proba_train = model.predict_proba(X_train)[:, 1]
    y_pred_proba_test = model.predict_proba(X_test)[:, 1]
    
    metrics_train = evaluate_model(y_train, y_pred_proba_train)
    metrics_test = evaluate_model(y_test, y_pred_proba_test)
    
    print("\nTRAIN metrics:")
    for k, v in metrics_train.items():
        print(f"  {k:25s} = {v:.4f}")
    
    print("\nTEST metrics:")
    for k, v in metrics_test.items():
        print(f"  {k:25s} = {v:.4f}")
    
    # =========================================================================
    # 6. SAVE REFERENCE DISTRIBUTION (for drift later)
    # =========================================================================
    print("\nSaving reference feature distribution (for PSI drift monitoring)...")
    
    ref_dist = {}
    for feat in FEATURE_ORDER:
        vals = train_feat[feat][train_feat["is_fraud"] == 0]  # legit train txns only
        ref_dist[feat] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "quantiles": {
                "q25": float(vals.quantile(0.25)),
                "q50": float(vals.quantile(0.50)),
                "q75": float(vals.quantile(0.75)),
            }
        }
    
    ref_path = Path(__file__).parent / "reference_dist.json"
    with open(ref_path, "w") as f:
        json.dump(ref_dist, f, indent=2)
    print(f"Saved to {ref_path}")
    
    # =========================================================================
    # 7. LOG TO MLFLOW
    # =========================================================================
    print("\nLogging to MLflow...")
    
    mlflow.set_experiment("fraudguard_offline")
    
    with mlflow.start_run():
        # params
        mlflow.log_param("dataset", "Sparkov")
        mlflow.log_param("split", "temporal (fraudTrain -> fraudTest)")
        mlflow.log_param("n_train", len(train_feat))
        mlflow.log_param("n_test", len(test_feat))
        mlflow.log_param("train_fraud_rate", f"{y_train.mean():.4%}")
        mlflow.log_param("test_fraud_rate", f"{y_test.mean():.4%}")
        mlflow.log_param("scale_pos_weight", round(scale_pos_weight, 2))
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 6)
        
        # metrics
        for k, v in metrics_train.items():
            mlflow.log_metric(f"train_{k}", v)
        for k, v in metrics_test.items():
            mlflow.log_metric(f"test_{k}", v)
        
        # model
        signature = infer_signature(X_train, model.predict_proba(X_train)[:, 1])
        mlflow.sklearn.log_model(
        model, "model", signature=signature,
        skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]
)
        
        # feature importance
        importance = dict(zip(FEATURE_ORDER, model.feature_importances_))
        for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            mlflow.log_metric(f"importance_{feat}", imp)
        
        run_id = mlflow.active_run().info.run_id
    
    print(f"MLflow run: {run_id}")
    
    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE")
    print("=" * 70)
    print(f"Model trained, evaluated, and logged to MLflow.")
    print(f"Reference distribution saved to {ref_path}")


if __name__ == "__main__":
    main()