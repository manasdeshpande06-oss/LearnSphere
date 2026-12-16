"""Thread-safe stdlib sliding-window rate limiter for auth, query, ingest, and recall routes."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status

from app.auth.security import get_current_user
from app.config import Settings, get_settings
from app.db.models import Users


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter using stdlib collections only."""

    def __init__(self, max_buckets: int = 10_000) -> None:
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._max_buckets = max(100, max_buckets)

    def reset(self) -> None:
        """Clear all rate-limit buckets (useful in tests)."""
        with self._lock:
            self._buckets.clear()

    def check(self, key: str, limit: int, window_seconds: float) -> tuple[bool, int]:
        """Record request if under `limit` in `window_seconds`; return `(allowed, retry_after_sec)`."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._buckets) >= self._max_buckets:
                stale_keys = [
                    k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff
                ]
                for k in stale_keys:
                    del self._buckets[k]

            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, math.ceil(bucket[0] + window_seconds - now))
                return False, retry_after

            bucket.append(now)
            return True, 0


rate_limiter = SlidingWindowRateLimiter()


def _is_rate_limit_active(settings: Settings) -> bool:
    return (
        settings.app_env.strip().lower() == "production"
        or bool(settings.rate_limit_enabled)
    )


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_hop = forwarded.split(",")[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit_by_ip(
    bucket_name: str,
    limit_getter: Callable[[Settings], int],
    window_seconds: float,
):
    """FastAPI dependency enforcing per-IP sliding-window limits when enabled."""

    def _dependency(request: Request) -> None:
        settings = get_settings()
        if not _is_rate_limit_active(settings):
            return
        limit = max(1, int(limit_getter(settings)))
        ip = _extract_client_ip(request)
        allowed, retry_after = rate_limiter.check(f"{bucket_name}:ip:{ip}", limit, window_seconds)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please slow down and try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency


def rate_limit_by_user(
    bucket_name: str,
    limit_getter: Callable[[Settings], int],
    window_seconds: float,
):
    """FastAPI dependency enforcing per-user sliding-window limits when enabled."""

    def _dependency(current_user: Users = Depends(get_current_user)) -> None:
        settings = get_settings()
        if not _is_rate_limit_active(settings):
            return
        limit = max(1, int(limit_getter(settings)))
        allowed, retry_after = rate_limiter.check(
            f"{bucket_name}:user:{current_user.id}", limit, window_seconds
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before sending more requests.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency

