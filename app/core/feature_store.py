"""
app/core/feature_store.py — the ONLINE half of the feature spine.

This is the counterpart to the accumulator in ml/train.py: it assembles a `CardState`
from Redis so that `ml.features.compute_features()` — the single source of truth — produces
the EXACT same vector online as it did offline. There is no feature math in this file; it
only reads/writes the raw history that a CardState summarises.

Redis layout (per card `c`):
  txns:{c}   ZSET   member = "<ts>\x1f<amt>\x1f<merchant>\x1f<uid>", score = unix ts.
             Holds this card's txns within the last 24h (largest window). assemble_state()
             reads them with a single ZRANGE (all members, ascending, WITHSCORES) and derives
             each velocity window in Python from the scores — one round trip, no per-window
             query. Trimming old members is ZREMRANGEBYSCORE.
  state:{c}  HASH   sum, count (-> card_avg_amount over ALL history), and last_ts/last_lat/
             last_lon/last_country (-> geo, time-since-last, is_new_country).

Why ZSET+HASH (not a Python list in a single key):
  - Velocity in each window is a range query on a sorted set: O(log n), no client-side
    scan, no deserialising the whole history per request.
  - Old entries evict two ways: explicit ZREMRANGEBYSCORE on read, and a TTL on the keys so
    idle cards free their memory. Memory stays bounded by *active* cards, not total cards.

Parity contract (enforced by tests/test_parity.py):
  Feeding a card's txns in time order through record()/get_features() must yield the same
  features as ml/train.py's offline accumulator. If you change one, change both — or the
  model's live predictions silently rot (train/serve skew).
"""

from __future__ import annotations

import uuid
from typing import Any

from ml.features import CardState, Transaction, compute_features

# Lookback windows in seconds. 24h is the largest → it bounds what we retain.
_ONE_MIN = 60
_ONE_HOUR = 3_600
_ONE_DAY = 86_400
# Keys live to 48h — comfortably past the largest (24h) feature window so an active card's
# history is never evicted mid-window, while idle cards still free their memory within 2 days.
_KEY_TTL = 2 * _ONE_DAY

# Unit-separator: won't appear in merchant names or numeric fields, so member parsing
# is unambiguous.
_SEP = "\x1f"


def _as_str(v: Any) -> str:
    """Redis may return bytes or str depending on decode_responses. Normalise to str."""
    return v.decode() if isinstance(v, (bytes, bytearray)) else v


class FeatureStore:
    """Assemble and update a card's online history in Redis."""

    def __init__(self, client: Any):
        # `client` is a redis.Redis (or compatible). Injected so tests use a fake.
        self.r = client

    @staticmethod
    def _txns_key(card_id: str) -> str:
        return f"txns:{card_id}"

    @staticmethod
    def _state_key(card_id: str) -> str:
        return f"state:{card_id}"

    # -- read path -----------------------------------------------------------
    def assemble_state(self, card_id: str, now_ts: float) -> CardState:
        """Build a CardState for a txn at `now_ts` from the card's PRIOR history.

        Called BEFORE record(), so the returned state reflects only earlier txns — exactly
        the causal guarantee the offline path gives.
        """
        txns_key = self._txns_key(card_id)

        # Drop anything strictly older than 24h (keeps the ZSET bounded).
        self.r.zremrangebyscore(txns_key, "-inf", f"({now_ts - _ONE_DAY}")

        # One range read returns every remaining (<=24h) prior txn with its ts.
        rows = self.r.zrange(txns_key, 0, -1, withscores=True)
        state_hash = self.r.hgetall(self._state_key(card_id))

        st = CardState()
        for member, score in rows:
            ts = float(score)
            _ts_s, amt_s, merchant, _uid = _as_str(member).split(_SEP)
            delta = now_ts - ts
            if delta <= _ONE_DAY:
                st.txn_times_24h.append(ts)
            if delta <= _ONE_HOUR:
                st.txn_times_1h.append(ts)
                st.amounts_1h.append(float(amt_s))
                st.merchants_1h.add(merchant)
            if delta <= _ONE_MIN:
                st.txn_times_1m.append(ts)

        if state_hash:
            h = {_as_str(k): _as_str(v) for k, v in state_hash.items()}
            count = float(h.get("count", 0) or 0)
            if count > 0:
                st.card_avg_amount = float(h["sum"]) / count
            st.last_ts = float(h["last_ts"]) if h.get("last_ts") not in (None, "") else None
            st.last_lat = float(h["last_lat"]) if h.get("last_lat") not in (None, "") else None
            st.last_lon = float(h["last_lon"]) if h.get("last_lon") not in (None, "") else None
            st.last_country = h.get("last_country") or None

        return st

    def get_features(self, txn: Transaction) -> dict[str, float]:
        """Assemble state at the txn's time and compute features via the shared spine.

        This is the public read entry point used by the /score hot path.
        """
        state = self.assemble_state(txn.card_id, txn.ts.timestamp())
        return compute_features(txn, state)

    # -- write path ----------------------------------------------------------
    def record(self, txn: Transaction) -> None:
        """Persist a txn into the card's history. Call AFTER computing its features.

        All writes go through a single pipeline (one round trip): add to the window ZSET,
        bump the running sum/count, overwrite last-txn state, and (re)set TTLs.
        """
        ts = txn.ts.timestamp()
        txns_key = self._txns_key(txn.card_id)
        state_key = self._state_key(txn.card_id)
        member = _SEP.join([f"{ts}", f"{txn.amount}", txn.merchant, uuid.uuid4().hex])

        pipe = self.r.pipeline()
        pipe.zadd(txns_key, {member: ts})
        pipe.hincrbyfloat(state_key, "sum", txn.amount)
        pipe.hincrbyfloat(state_key, "count", 1)
        pipe.hset(
            state_key,
            mapping={
                "last_ts": ts,
                "last_lat": txn.lat,
                "last_lon": txn.lon,
                "last_country": txn.country,
            },
        )
        pipe.expire(txns_key, _KEY_TTL)
        pipe.expire(state_key, _KEY_TTL)
        pipe.execute()

    # -- ops -----------------------------------------------------------------
    def approx_cache_size(self) -> int:
        """Rough Redis key count for the feature_store_cache_size gauge."""
        try:
            return int(self.r.dbsize())
        except Exception:
            return -1


def get_feature_store() -> FeatureStore:
    """Factory: build a FeatureStore against the configured Redis (decoded responses)."""
    import redis  # local import so tests that inject a fake don't need a live redis
    from app.config import get_settings

    client = redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
    return FeatureStore(client)
