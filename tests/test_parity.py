"""
tests/test_parity.py — THE test that guards the whole architecture.

We feed one card's transactions, in time order, through BOTH:
  - the OFFLINE path: ml.train.build_training_frame (the exact code that trained the model)
  - the ONLINE path:  app.feature_store.FeatureStore over an in-memory Redis
and assert the resulting feature vectors are identical. If this ever fails, training and
serving have diverged and live predictions can't be trusted.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.core.feature_store import FeatureStore
from ml.features import FEATURE_ORDER, Transaction
from ml.train import build_training_frame
from tests.fakes import FakeRedis


def _mk_ts(unix: float) -> pd.Timestamp:
    return pd.Timestamp(unix, unit="s", tz="UTC")


# A sequence exercising: cold start, 1m/1h/24h windows, a >24h gap (window reset),
# a country change, geo movement, and card isolation (two cards interleaved).
BASE = 1_600_000_000  # 2020-09-13, arbitrary fixed epoch
ROWS = [
    # card,   amt,   merchant,        lat,     lon,      country, ts
    ("A",   50.0,  "grocer",        40.00,  -74.00,   "NJ",  BASE + 0),
    ("B",  500.0,  "electronics",   34.05, -118.24,   "CA",  BASE + 10),
    ("A",   20.0,  "coffee",        40.00,  -74.00,   "NJ",  BASE + 30),       # +30s -> 1m window
    ("A",  300.0,  "electronics",   40.10,  -74.20,   "NJ",  BASE + 1800),     # +30m -> 1h window
    ("A",   80.0,  "gas",           41.00,  -75.00,   "NJ",  BASE + 4000),     # +~67m -> out of 1h
    ("A", 1000.0,  "luxury",        34.05, -118.24,   "CA",  BASE + 5000),     # country change + big geo
    ("A",   25.0,  "grocer",        40.00,  -74.00,   "NJ",  BASE + 200_000),  # >24h gap -> windows reset
]

COLUMNS = ["card_id", "amt", "merchant", "lat", "long", "country", "ts"]


def _build_df() -> pd.DataFrame:
    df = pd.DataFrame([dict(zip(COLUMNS, r)) for r in ROWS])
    df["ts"] = df["ts"].apply(_mk_ts)
    df["is_fraud"] = 0
    return df.sort_values("ts").reset_index(drop=True)


def test_online_features_match_offline_exactly():
    df = _build_df()

    # OFFLINE: the real training feature builder.
    offline = build_training_frame(df, {})[FEATURE_ORDER].reset_index(drop=True)

    # ONLINE: assemble from Redis (compute BEFORE record, mirroring the causal order).
    store = FeatureStore(FakeRedis())
    online_rows = []
    for row in df.itertuples(index=False):
        txn = Transaction(
            card_id=row.card_id, amount=float(row.amt), merchant=str(row.merchant),
            lat=float(row.lat), lon=float(row.long), country=str(row.country), ts=row.ts,
        )
        online_rows.append(store.get_features(txn))
        store.record(txn)
    online = pd.DataFrame(online_rows)[FEATURE_ORDER]

    # Exact parity (allow float epsilon for divisions like amount_vs_card_avg).
    for i in range(len(df)):
        for feat in FEATURE_ORDER:
            assert online[feat].iloc[i] == pytest.approx(offline[feat].iloc[i], abs=1e-9), (
                f"row {i} feature {feat}: online={online[feat].iloc[i]} "
                f"offline={offline[feat].iloc[i]}"
            )


def test_windows_reset_after_24h_gap():
    """The last A txn is >24h after the prior one: velocity windows must be ~0."""
    df = _build_df()
    store = FeatureStore(FakeRedis())
    last_feats = None
    for row in df.itertuples(index=False):
        txn = Transaction(
            card_id=row.card_id, amount=float(row.amt), merchant=str(row.merchant),
            lat=float(row.lat), lon=float(row.long), country=str(row.country), ts=row.ts,
        )
        last_feats = store.get_features(txn)
        store.record(txn)
    # final row is card A after a >24h gap
    assert last_feats["velocity_1h"] == 0.0
    assert last_feats["velocity_24h"] == 0.0
    assert last_feats["amount_sum_1h"] == 0.0
