"""Keep the worker's memory bounded on a 512 MB host.

Parsing a near-limit upload (20 MB of CSV text, mostly the ImportedDlls/ImportedSymbols
columns) and running the TF-IDF pipeline over it allocates a few hundred MB of short-lived
objects. Nothing is kept afterwards (uploads and results live on disk), but:

- two such calls on different gunicorn threads would peak together;
- pandas frames are often freed only by the cyclic garbage collector, which may not run
  for a long time after a large call;
- glibc keeps freed memory in per-thread arenas instead of returning it to the system, so
  each thread that once ran a big call keeps its high-water mark.

:func:`heavy_call` therefore runs one heavy section at a time per process and, when it ends,
collects garbage and asks glibc to return free memory (``malloc_trim``; a no-op elsewhere).
The Dockerfile also sets ``MALLOC_ARENA_MAX=2``.
"""

from __future__ import annotations

import ctypes
import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager

_HEAVY_LOCK = threading.Lock()


def _load_malloc_trim(library: str = "libc.so.6"):
    try:
        return ctypes.CDLL(library).malloc_trim  # glibc only (Linux images)
    except (OSError, AttributeError):  # macOS, musl: nothing to trim
        return None


_MALLOC_TRIM = _load_malloc_trim()


def release_memory() -> bool:
    """Collect cyclic garbage and return free heap pages to the OS; True if trimmed."""
    gc.collect()
    if _MALLOC_TRIM is None:
        return False
    _MALLOC_TRIM(0)
    return True


@contextmanager
def heavy_call() -> Iterator[None]:
    """Run a file parse or model call alone in this process, then release memory."""
    with _HEAVY_LOCK:
        try:
            yield
        finally:
            release_memory()
