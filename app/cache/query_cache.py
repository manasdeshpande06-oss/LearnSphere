"""Thread-safe pure-Python LRU + TTL query cache with per-user invalidation."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


def normalize_query(query: str) -> str:
    """Normalize whitespace and casing for cache key matching."""
    return " ".join(query.strip().lower().split())


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class QueryCache:
    """Thread-safe LRU + TTL cache keyed by `(user_id, source_id_or_ALL, normalized_query)`."""

    def __init__(self, ttl_seconds: float = 600.0, max_size: int = 256) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        if max_size <= 0:
            raise ValueError("max_size must be positive.")
        self._ttl_seconds = float(ttl_seconds)
        self._max_size = int(max_size)
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[int, str, str], _CacheEntry] = OrderedDict()

    @staticmethod
    def _make_key(user_id: int, source_id: str | None, query: str) -> tuple[int, str, str]:
        return (user_id, source_id or "ALL", normalize_query(query))

    def get(self, user_id: int, source_id: str | None, query: str) -> Any | None:
        """Return cached value if present and unexpired, else None."""
        key = self._make_key(user_id, source_id, query)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return entry.value

    def set(self, user_id: int, source_id: str | None, query: str, value: Any) -> None:
        """Insert or update a cached response and enforce LRU capacity."""
        key = self._make_key(user_id, source_id, query)
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._store[key] = _CacheEntry(value=value, expires_at=expires_at)
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def invalidate_user(self, user_id: int) -> int:
        """Remove all cached entries belonging to `user_id`."""
        with self._lock:
            keys_to_delete = [k for k in self._store if k[0] == user_id]
            for key in keys_to_delete:
                del self._store[key]
            return len(keys_to_delete)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

