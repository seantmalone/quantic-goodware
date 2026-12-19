"""A small in-memory sliding-window rate limiter.

The app runs as one gunicorn worker with several threads, so process memory is shared by
every request; a lock guards the counters. Limits reset on restart, which is acceptable for
a demo-scale service (the daily AI-call cap, which protects spend, is persisted on disk).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(
        self, *, clock: Callable[[], float] = time.monotonic, window: float = WINDOW_SECONDS
    ):
        self.clock = clock
        self.window = window
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()
        self._last_prune = 0.0

    def hit(self, checks: list[tuple[str, str, int]]) -> float | None:
        """Record one request against every ``(bucket, key, limit)``.

        Returns ``None`` when every limit allows it (the hit is then counted everywhere),
        or the number of seconds until the tightest blocked window frees a slot (nothing is
        counted). A limit of 0 disables that check.
        """
        now = self.clock()
        with self._lock:
            self._prune(now)
            wait = 0.0
            for bucket, key, limit in checks:
                if limit <= 0:
                    continue
                q = self._hits.get((bucket, key))
                if q is None:
                    continue
                while q and now - q[0] >= self.window:
                    q.popleft()
                if len(q) >= limit:
                    wait = max(wait, self.window - (now - q[0]))
            if wait > 0:
                return wait
            for bucket, key, limit in checks:
                if limit > 0:
                    self._hits.setdefault((bucket, key), deque()).append(now)
            return None

    def _prune(self, now: float) -> None:
        if now - self._last_prune < self.window:
            return
        self._last_prune = now
        stale = [k for k, q in self._hits.items() if not q or now - q[-1] >= self.window]
        for k in stale:
            del self._hits[k]
