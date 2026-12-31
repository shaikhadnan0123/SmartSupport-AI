"""API security helpers: optional X-API-Key authentication and sliding-window rate limiting."""

from __future__ import annotations

import hmac
import os
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Header, HTTPException, Request, status


class InMemoryRateLimiter:
    """Thread-safe sliding-window per-client rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, client_key: str) -> None:
        """Raise HTTP 429 if client exceeds request rate within the active window."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[client_key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Rate limit exceeded "
                        f"({self.max_requests} requests/{self.window_seconds}s)."
                    ),
                )
            dq.append(now)


def _resolve_configured_secret(env_vars: tuple[str, ...]) -> str:
    """Return the first non-empty stripped secret from ordered environment variables."""
    for name in env_vars:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _verify_header_against_env(
    x_api_key: str | None,
    env_vars: tuple[str, ...],
    error_message: str,
) -> None:
    """Enforce constant-time X-API-Key validation when a matching env secret is set."""
    expected = _resolve_configured_secret(env_vars)
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "unauthorized",
                "message": error_message,
                "details": None,
            },
        )


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce X-API-Key header when SMARTSUPPORT_API_KEY is configured."""
    _verify_header_against_env(
        x_api_key=x_api_key,
        env_vars=("SMARTSUPPORT_API_KEY",),
        error_message="Invalid or missing X-API-Key header.",
    )


def verify_admin_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce admin X-API-Key via SMARTSUPPORT_ADMIN_KEY (fallback: SMARTSUPPORT_API_KEY)."""
    _verify_header_against_env(
        x_api_key=x_api_key,
        env_vars=("SMARTSUPPORT_ADMIN_KEY", "SMARTSUPPORT_API_KEY"),
        error_message="Invalid or missing admin X-API-Key header.",
    )


def client_identifier(request: Request) -> str:
    """Extract client IP address safely for rate limiting."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
