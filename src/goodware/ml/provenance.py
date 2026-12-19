"""Provenance helpers: git state, library versions, timestamps, JSON-safe conversion."""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from goodware.data.source import ROOT

LIBRARIES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "lightgbm",
    "xgboost",
    "catboost",
    "torch",
)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=20
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_commit() -> str | None:
    return _git("rev-parse", "HEAD")


def git_dirty(*paths: str) -> bool | None:
    """True if tracked files (optionally limited to ``paths``) differ from HEAD."""
    out = _git("status", "--porcelain", "--untracked-files=no", "--", *paths)
    return None if out is None else bool(out)


def last_commit_touching(path: Path) -> str | None:
    """Hash of the last commit that changed ``path`` (None outside the repository)."""
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        return None
    return _git("log", "-1", "--format=%H", "--", str(path.relative_to(ROOT))) or None


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            try:  # xgboost-cpu installs the same module under another distribution name
                out[name] = importlib.metadata.version(f"{name}-cpu")
            except importlib.metadata.PackageNotFoundError:
                out[name] = None
    return out


def machine() -> dict[str, Any]:
    import os

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def now() -> str:
    return dt.datetime.now(dt.UTC).astimezone().isoformat(timespec="seconds")


def jsonable(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and tuples into JSON-serialisable values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj
