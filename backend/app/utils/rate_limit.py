"""Lightweight thread-safe per-user sliding-window API rate limiter (zero external dependencies)."""

from collections import defaultdict, deque
import math
from threading import Lock
import time

from fastapi import Depends, HTTPException, status

from app.utils.auth import AuthenticatedUser, get_current_user

_LIMITER_LOCK = Lock()
_BUCKETS: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def reset_rate_limits() -> None:
    """Clear all in-memory rate-limit windows (used by tests)."""
    with _LIMITER_LOCK:
        _BUCKETS.clear()


def check_rate_limit(scope: str, key: str, max_requests: int, window_seconds: float) -> None:
    """Enforce a sliding-window limit, raising HTTP 429 with Retry-After when exceeded."""
    now = time.monotonic()
    cutoff = now - window_seconds
    bucket_key = (scope, key)

    with _LIMITER_LOCK:
        q = _BUCKETS[bucket_key]
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= max_requests:
            retry_after = max(1, math.ceil(window_seconds - (now - q[0])))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for {scope}. Please retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
        q.append(now)


def require_rate_limit(scope: str, max_requests: int, window_seconds: float = 60.0):
    """FastAPI dependency factory enforcing a per-user sliding-window limit."""

    def _dependency(current_user: AuthenticatedUser = Depends(get_current_user)) -> None:
        check_rate_limit(
            scope=scope,
            key=str(current_user.id),
            max_requests=max_requests,
            window_seconds=window_seconds,
        )

    return _dependency


limit_llm_requests = require_rate_limit("LLM generation", max_requests=20, window_seconds=60.0)
limit_agent_requests = require_rate_limit("research agent", max_requests=8, window_seconds=60.0)
limit_upload_requests = require_rate_limit("document upload", max_requests=15, window_seconds=60.0)
