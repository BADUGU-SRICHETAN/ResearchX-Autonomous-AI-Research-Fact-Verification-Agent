import threading
import time

from fastapi import HTTPException, Request, Response

from backend.config import (
    RESEARCH_RATE_LIMIT,
    RESEARCH_RATE_WINDOW_SECONDS,
)


class InMemoryRateLimiter:

    def __init__(self, limit, window_seconds):

        if limit <= 0:
            raise ValueError("Rate limit must be positive.")

        if window_seconds <= 0:
            raise ValueError("Rate window must be positive.")

        self.limit = limit
        self.window_seconds = window_seconds

        self.requests = {}

        self.lock = threading.Lock()

        self.cleanup_interval = min(
            window_seconds,
            60,
        )

        self.last_cleanup = time.monotonic()

    def _cleanup_expired_entries(self, now):

        if now - self.last_cleanup < self.cleanup_interval:
            return

        expired_clients = [
            client_ip
            for client_ip, (window_start, count)
            in self.requests.items()
            if now - window_start >= self.window_seconds
        ]

        for client_ip in expired_clients:
            del self.requests[client_ip]

        self.last_cleanup = now

    def check(self, client_ip):

        now = time.monotonic()

        with self.lock:

            self._cleanup_expired_entries(now)

            window_start, count = self.requests.get(
                client_ip,
                (now, 0),
            )

            if now - window_start >= self.window_seconds:

                window_start = now
                count = 0

            reset_after = max(
                1,
                int(self.window_seconds - (now - window_start)),
            )

            if count >= self.limit:

                return False, 0, reset_after

            count += 1

            self.requests[client_ip] = (
                window_start,
                count,
            )

            remaining = max(
                0,
                self.limit - count,
            )

            return True, remaining, reset_after

    def clear(self):

        with self.lock:
            self.requests.clear()
            self.last_cleanup = time.monotonic()


research_rate_limiter = InMemoryRateLimiter(
    limit=RESEARCH_RATE_LIMIT,
    window_seconds=RESEARCH_RATE_WINDOW_SECONDS,
)


async def enforce_research_rate_limit(
    request: Request,
    response: Response,
):

    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    allowed, remaining, reset_after = (
        research_rate_limiter.check(client_ip)
    )

    if not allowed:

        raise HTTPException(
            status_code=429,
            detail="Too many research requests. Please try again later.",
            headers={
                "Retry-After": str(reset_after),
                "X-RateLimit-Limit": str(
                    research_rate_limiter.limit
                ),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(reset_after),
            },
        )

    response.headers["X-RateLimit-Limit"] = str(
        research_rate_limiter.limit
    )

    response.headers["X-RateLimit-Remaining"] = str(
        remaining
    )

    response.headers["X-RateLimit-Reset"] = str(
        reset_after
    )
