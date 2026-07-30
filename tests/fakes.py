"""
tests/fakes.py — a minimal in-memory Redis standing in for a real server.

Implements ONLY the commands app/feature_store.py uses (zadd, zrange,
zremrangebyscore, hgetall, hincrbyfloat, hset, expire, dbsize, pipeline). It mimics
decode_responses=True (returns str). Not a general Redis — just enough to test our store
without a live server and without adding a fakeredis dependency.
"""

from __future__ import annotations

from typing import Any


def _parse_bound(b: Any) -> tuple[float, bool]:
    """Return (value, exclusive) for a ZSET score bound like 5, '-inf', '(5.0'."""
    if isinstance(b, str):
        if b in ("-inf", "+inf", "inf"):
            return float(b), False
        if b.startswith("("):
            return float(b[1:]), True
    return float(b), False


class FakeRedis:
    def __init__(self) -> None:
        self._z: dict[str, dict[str, float]] = {}   # key -> {member: score}
        self._h: dict[str, dict[str, str]] = {}     # key -> {field: value}

    # -- sorted sets ---------------------------------------------------------
    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        z = self._z.setdefault(key, {})
        added = sum(1 for m in mapping if m not in z)
        for member, score in mapping.items():
            z[member] = float(score)
        return added

    def zremrangebyscore(self, key: str, min_: Any, max_: Any) -> int:
        z = self._z.get(key)
        if not z:
            return 0
        lo, lo_excl = _parse_bound(min_)
        hi, hi_excl = _parse_bound(max_)
        doomed = [
            m for m, s in z.items()
            if (s > lo if lo_excl else s >= lo) and (s < hi if hi_excl else s <= hi)
        ]
        for m in doomed:
            del z[m]
        return len(doomed)

    def zrange(self, key: str, start: int, stop: int, withscores: bool = False):
        z = self._z.get(key, {})
        ordered = sorted(z.items(), key=lambda kv: (kv[1], kv[0]))
        stop = len(ordered) if stop == -1 else stop + 1
        window = ordered[start:stop]
        if withscores:
            return [(m, s) for m, s in window]
        return [m for m, _ in window]

    # -- hashes --------------------------------------------------------------
    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self._h.get(key, {}))

    def hincrbyfloat(self, key: str, field: str, amount: float) -> float:
        h = self._h.setdefault(key, {})
        new = float(h.get(field, 0) or 0) + float(amount)
        h[field] = repr(new)
        return new

    def hset(self, key: str, mapping: dict[str, Any]) -> int:
        h = self._h.setdefault(key, {})
        for f, v in mapping.items():
            h[f] = str(v)
        return len(mapping)

    # -- misc ----------------------------------------------------------------
    def expire(self, key: str, ttl: int) -> bool:
        return key in self._z or key in self._h

    def dbsize(self) -> int:
        return len(set(self._z) | set(self._h))

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def flushdb(self) -> None:
        self._z.clear()
        self._h.clear()

    def pipeline(self) -> "FakePipeline":
        return FakePipeline(self)


class FakePipeline:
    """Buffers commands and applies them on execute() (atomicity not modelled)."""

    def __init__(self, parent: FakeRedis) -> None:
        self._parent = parent
        self._ops: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):
        def queue(*args, **kwargs):
            self._ops.append((name, args, kwargs))
            return self
        return queue

    def execute(self) -> list:
        results = []
        for name, args, kwargs in self._ops:
            results.append(getattr(self._parent, name)(*args, **kwargs))
        self._ops.clear()
        return results
