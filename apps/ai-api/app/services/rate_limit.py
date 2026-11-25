import time
from collections import defaultdict, deque

from app.core.config import settings


class RateLimiter:
    """In-memory sliding window limiter; state is lost on restart."""

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> float:
        """Registers a hit and returns 0, or seconds to wait if the limit is exceeded."""
        if self.limit <= 0:
            return 0.0

        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] >= self.window:
            hits.popleft()

        if len(hits) >= self.limit:
            return self.window - (now - hits[0])

        hits.append(now)
        return 0.0


completion_limiter = RateLimiter(settings.rate_limit_per_minute)
