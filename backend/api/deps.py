"""Cross-cutting API dependencies: API-key auth and request rate limiting."""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import Header, HTTPException, Query, Request, WebSocket, status

from backend.config.settings import settings


def _configured_key() -> Optional[str]:
    return os.getenv("DARKRAI_API_KEY") or settings.DARKRAI_API_KEY


def _matches(candidate: Optional[str], expected: str) -> bool:
    return candidate is not None and hmac.compare_digest(candidate.encode(), expected.encode())


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Enforce the API key on HTTP routes when one is configured."""
    expected = _configured_key()
    if expected and not _matches(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing or invalid X-API-Key header")


async def websocket_authorized(websocket: WebSocket, api_key: Optional[str] = Query(default=None)) -> bool:
    expected = _configured_key()
    if expected and not _matches(api_key, expected):
        await websocket.close(code=4401)
        return False
    return True


class RateLimiter:
    """Sliding-window limiter keyed by client address (single-process deployment)."""

    def __init__(self, limit_per_minute: int):
        self.limit = limit_per_minute
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            window = self._hits[key]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.limit:
                retry_after = int(60 - (now - window[0])) + 1
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            window.append(now)


run_limiter = RateLimiter(settings.DARKRAI_RATE_LIMIT_PER_MINUTE)


def limit_runs(request: Request) -> None:
    run_limiter.check(request.client.host if request.client else "unknown")
