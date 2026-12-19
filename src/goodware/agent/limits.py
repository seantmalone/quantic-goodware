"""App-wide daily cap on AI model calls, persisted so a restart does not reset it."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path


class DailyCallCounter:
    """Counts model calls per UTC day in a small JSON file.

    One process (gunicorn with one worker and several threads) is assumed: a thread lock
    guards the read-modify-write and the file is replaced atomically.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        cap: int,
        *,
        clock: Callable[[], float] = time.time,
    ):
        self.path = Path(path)
        self.cap = cap
        self.clock = clock
        self._lock = threading.Lock()

    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m-%d")

    def _read(self) -> dict[str, object]:
        try:
            data = json.loads(self.path.read_text())
            if isinstance(data, dict):
                return data
        except (FileNotFoundError, ValueError):
            pass
        return {}

    def _write(self, data: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".usage-")
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh)
        os.replace(tmp, self.path)

    def used_today(self) -> int:
        with self._lock:
            data = self._read()
            return int(data.get("count", 0)) if data.get("date") == self._today() else 0

    def try_acquire(self) -> bool:
        """Count one call and return True, or return False if today's cap is reached."""
        with self._lock:
            today = self._today()
            data = self._read()
            count = int(data.get("count", 0)) if data.get("date") == today else 0
            if count >= self.cap:
                return False
            self._write({"date": today, "count": count + 1})
            return True
