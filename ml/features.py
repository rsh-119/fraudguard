"""
ml/features.py — THE SPINE of FraudGuard.

This module is the SINGLE SOURCE OF TRUTH for feature definitions.
It is imported by BOTH:
  - ml/train.py            (offline: compute features over historical rows to train the model)
  - app/core/feature_store.py (online: compute the SAME features live from Redis at request time)

Why this matters: if training features and serving features are computed by two
different pieces of code, they will silently diverge (train/serve skew) and your
model's live predictions will be garbage even though offline metrics look fine.
By defining every feature ONCE here, both worlds are guaranteed identical.

Design rule: the functions here operate on a plain "card state" dict — a small
summary of a card's recent history — plus the current transaction. They know
NOTHING about Redis or pandas. That keeps them pure, testable, and reusable by
both the offline (pandas) and online (Redis) callers, which are responsible for
*assembling* the card_state and then calling compute_features().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime


# ---------------------------------------------------------------------------
# The canonical feature list. The model is trained on EXACTLY these, in THIS
# order. Both offline and online paths must produce a vector in this order.
# If you add a feature, add it here and everything else follows.
# ---------------------------------------------------------------------------
FEATURE_ORDER: list[str] = [
    "amount",
    "velocity_1m",
    "velocity_1h",
    "velocity_24h",
    "amount_sum_1h",
    "amount_vs_card_avg",
    "distinct_merchants_1h",
    "seconds_since_last_txn",
    "geo_distance_from_last",
    "speed_kmh",
    "is_new_country",
    "hour_of_day",
    "day_of_week",
]


@dataclass
class Transaction:
    """One incoming transaction. RAW fields only — the same fields a real
    payment processor would send. NOTE: no precomputed features here; that is
    the whole point (the client sends raw data, WE compute the features)."""
    card_id: str
    amount: float
    merchant: str
    lat: float
    lon: float
    country: str
    ts: datetime  # transaction timestamp (timezone-aware, UTC)


@dataclass
class CardState:
    """A summary of a card's recent history, assembled by the caller.

    - The ONLINE caller (feature_store.py) builds this by querying Redis.
    - The OFFLINE caller (train.py) builds this by looking back over prior rows.

    Both then hand it to compute_features() so the math is identical.
    """
    # transaction timestamps within lookback windows (unix seconds)
    txn_times_1m: list[float] = field(default_factory=list)
    txn_times_1h: list[float] = field(default_factory=list)
    txn_times_24h: list[float] = field(default_factory=list)
    # amounts in the last hour, for sum / average
    amounts_1h: list[float] = field(default_factory=list)
    # distinct merchants seen in the last hour
    merchants_1h: set[str] = field(default_factory=set)
    # running average amount over the card's full known history
    card_avg_amount: float = 0.0
    # the card's previous transaction (None if this is the first time we see it)
    last_ts: float | None = None
    last_lat: float | None = None
    last_lon: float | None = None
    last_country: str | None = None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points, in kilometers.
    Used for geo_distance_from_last and (with time) the impossible-travel speed.
    """
    r = 6371.0  # earth radius km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def compute_features(txn: Transaction, state: CardState) -> dict[str, float]:
    """Compute the full feature dict for one transaction given the card's state.

    This is the ONLY place feature math lives. Called identically offline & online.
    Returns a dict keyed by FEATURE_ORDER names.
    """
    now = txn.ts.timestamp()

    # --- velocity: how many transactions in each rolling window ---
    # (state lists already contain only txns within the window; length = count)
    velocity_1m = float(len(state.txn_times_1m))
    velocity_1h = float(len(state.txn_times_1h))
    velocity_24h = float(len(state.txn_times_24h))

    # --- amount aggregates in the last hour ---
    amount_sum_1h = float(sum(state.amounts_1h))

    # --- current amount vs this card's historical average ---
    # guard divide-by-zero for a card's very first transaction
    if state.card_avg_amount > 0:
        amount_vs_card_avg = txn.amount / state.card_avg_amount
    else:
        amount_vs_card_avg = 1.0  # neutral: "in line with itself" when unknown

    distinct_merchants_1h = float(len(state.merchants_1h))

    # --- time since previous transaction on this card ---
    if state.last_ts is not None:
        seconds_since_last_txn = max(0.0, now - state.last_ts)
    else:
        # first-ever sighting: use a large sentinel (means "no recent activity")
        seconds_since_last_txn = 86_400.0  # 24h

    # --- geo distance from previous location, and implied travel speed ---
    if state.last_lat is not None and state.last_lon is not None:
        geo_distance_from_last = _haversine_km(
            state.last_lat, state.last_lon, txn.lat, txn.lon
        )
        hours = seconds_since_last_txn / 3600.0
        # speed_kmh: absurdly high => "impossible travel" (card used in two far
        # places within minutes) — a classic fraud signal. Guard tiny denominators.
        speed_kmh = geo_distance_from_last / hours if hours > 1e-6 else 0.0
    else:
        geo_distance_from_last = 0.0
        speed_kmh = 0.0

    # --- did this card just appear in a new country? ---
    is_new_country = 1.0 if (
        state.last_country is not None and txn.country != state.last_country
    ) else 0.0

    # --- simple temporal features from the timestamp ---
    hour_of_day = float(txn.ts.hour)
    day_of_week = float(txn.ts.weekday())  # Mon=0 .. Sun=6

    features = {
        "amount": float(txn.amount),
        "velocity_1m": velocity_1m,
        "velocity_1h": velocity_1h,
        "velocity_24h": velocity_24h,
        "amount_sum_1h": amount_sum_1h,
        "amount_vs_card_avg": float(amount_vs_card_avg),
        "distinct_merchants_1h": distinct_merchants_1h,
        "seconds_since_last_txn": float(seconds_since_last_txn),
        "geo_distance_from_last": float(geo_distance_from_last),
        "speed_kmh": float(speed_kmh),
        "is_new_country": is_new_country,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
    }
    return features


def features_to_vector(features: dict[str, float]) -> list[float]:
    """Turn a feature dict into an ordered list for the model.
    Guarantees the model always receives features in FEATURE_ORDER."""
    return [features[name] for name in FEATURE_ORDER]