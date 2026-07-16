"""
ml/train.py — Train XGBoost fraud model on Sparkov data.

Pipeline:
  1. Load and prepare data (ml/data/prepare.py)
  2. For each txn in time order: build CardState from prior txns
  3. Compute features (ml/features.py)
  4. Train XGBoost with scale_pos_weight for imbalance
  5. Evaluate with PR-AUC / recall@FPR
  6. Log to MLflow + save reference distribution
"""

import sys
from pathlib import Path
from collections import defaultdict
import json

# Add parent directory to path so ml imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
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


def build_card_state(history: list, txn_ts_float: float) -> CardState:
    """
    Assemble a CardState from a card's prior transactions.
    
    Args:
        history: list of dicts {ts, amt, merchant, lat, lon, country} in time order
        txn_ts_float: current transaction timestamp (unix seconds)
    
    Returns:
        CardState with windows populated
    """
    now = txn_ts_float
    st = CardState()
    amounts_all = []
    
    for h in history:
        t = h["ts"]
        delta = now - t
        
        # build window lists (only txns strictly BEFORE now)
        if delta <= 60:        st.txn_times_1m.append(t)
        if delta <= 3600:      
            st.txn_times_1h.append(t)
            st.amounts_1h.append(h["amt"])
            st.merchants_1h.add(h["merchant"])
        if delta <= 86400:     st.txn_times_24h.append(t)
        
        amounts_all.append(h["amt"])
    
    # rolling card average over all known history
    if amounts_all:
        st.card_avg_amount = float(np.mean(amounts_all))
    
    # previous txn (last one in the sorted history)
    if history:
        last = history[-1]
        st.last_ts = last["ts"]
        st.last_lat = last["lat"]
        st.last_lon = last["lon"]
        st.last_country = last["country"]
    
    return st


def build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features for all transactions.
    
    For each txn (in time order), reads its card's prior history, builds CardState,
    computes features, then records the txn to the history.
    """
    rows = []
    card_history = defaultdict(list)
    
    total = len(df)
    for i, row in df.iterrows():
        if (i + 1) % 50000 == 0:
            print(f"  {i+1:,} / {total:,} txns processed")
        
        # Build the current transaction
        txn = Transaction(
            card_id=row["card_id"],
            amount=float(row["amt"]),
            merchant=str(row["merchant"]),
            lat=float(row["lat"]),
            lon=float(row["long"]),
            country=str(row["country"]),
            ts=row["ts"],
        )
        
        # Build CardState from PRIOR txns only (before this one)
        state = build_card_state(card_history[row["card_id"]], row["ts"].timestamp())
        
        # Compute features using the shared module
        feats = compute_features(txn, state)
        feats["is_fraud"] = int(row["is_fraud"])
        rows.append(feats)
        
        # AFTER computing features, record this txn to history
        card_history[row["card_id"]].append({
            "ts": row["ts"].timestamp(),
            "amt": float(row["amt"]),
            "merchant": str(row["merchant"]),
            "lat": float(row["lat"]),
            "lon": float(row["long"]),
            "country": str(row["country"]),
        })
    
    feat_df = pd.DataFrame(rows)
    return feat_df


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
    
    csv_path = Path(__file__).parent / "data" / "raw" / "fraudTest.csv"
    df = load_and_prepare(str(csv_path))
    
    # =========================================================================
    # 2. BUILD FEATURES
    # =========================================================================
    print("\nBuilding features (computing CardState + features for each txn)...")
    feat_df = build_training_frame(df)
    
    print(f"\nFeature frame shape: {feat_df.shape}")
    print("Features:")
    print(feat_df.head())
    print("\nFeature stats by class:")
    print(feat_df.groupby("is_fraud")[FEATURE_ORDER].mean())
    
    # =========================================================================
    # 3. TRAIN/TEST SPLIT
    # =========================================================================
    X = feat_df[FEATURE_ORDER]
    y = feat_df["is_fraud"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\nTrain: {X_train.shape[0]:,}, Test: {X_test.shape[0]:,}")
    print(f"Train fraud rate: {y_train.mean():.4%}, Test fraud rate: {y_test.mean():.4%}")
    
    # =========================================================================
    # 4. TRAIN XGBOOST
    # =========================================================================
    print("\nTraining XGBoost...")
    
    # Your imbalance ratio from EDA: 258:1
    scale_pos_weight = 258
    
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
        vals = feat_df[feat][feat_df["is_fraud"] == 0]  # legit txns only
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
        mlflow.log_param("n_transactions", len(feat_df))
        mlflow.log_param("fraud_rate", f"{y.mean():.4%}")
        mlflow.log_param("scale_pos_weight", scale_pos_weight)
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