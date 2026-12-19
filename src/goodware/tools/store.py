"""Session-scoped storage on the local filesystem.

Layout under ``base_dir``::

    sessions/<session_id>/
        uploads/<file_id>.csv        the uploaded bytes, unchanged
        uploads/<file_id>.json       metadata (file name, rows, has_label, ...)
        results/<result_id>.json     the tool's full summary (what get_result returns)
        results/<result_id>.csv      the per-row table (download)
        history.json                 conversation history sent to the AI model
        activity.jsonl               one JSON line per agent turn
        fail_next_tool               present = the next dispatched tool call fails

Isolation: every lookup is scoped to one session directory, and ids are checked against
strict patterns before they touch the filesystem, so ``../`` or another session's id can
never resolve to a file. A file or result id from another session is simply "not found".
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from goodware.data.schema import LABEL
from goodware.data.validation import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_ROWS,
    FileValidationError,
    check_columns,
    read_csv_bytes,
)

from .memory import heavy_call

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
FILE_ID_RE = re.compile(r"^f_[0-9a-f]{12}$")
RESULT_ID_RE = re.compile(r"^r_[0-9a-f]{12}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


class StoreError(Exception):
    """A lookup failed; ``code`` is machine-readable (unknown_file, unknown_result, ...)."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class UploadRejected(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class UploadInfo:
    file_id: str
    filename: str
    rows: int
    has_label: bool
    size_bytes: int
    uploaded_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        label = "has a Label column" if self.has_label else "no Label column"
        return f'{self.file_id} "{self.filename}" ({self.rows} rows, {label})'


def new_session_id() -> str:
    return secrets.token_urlsafe(24)


def safe_filename(name: str, limit: int = 60) -> str:
    """Keep a display-safe file name: letters, digits, ``._ -``; no paths or newlines."""
    base = os.path.basename(str(name).replace("\\", "/"))
    cleaned = _SAFE_NAME_RE.sub("_", base).strip(" .") or "upload.csv"
    return cleaned[:limit]


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class SessionStore:
    def __init__(
        self,
        base_dir: str | os.PathLike[str],
        *,
        max_upload_bytes: int = DEFAULT_MAX_BYTES,
        max_upload_rows: int = DEFAULT_MAX_ROWS,
    ):
        self.base_dir = Path(base_dir)
        self.sessions_dir = self.base_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = max_upload_bytes
        self.max_upload_rows = max_upload_rows
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # --- sessions -------------------------------------------------------------------

    def session_dir(self, session_id: str, *, create: bool = True) -> Path:
        if not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
            raise StoreError("invalid_session", "Invalid session id.")
        path = self.sessions_dir / session_id
        if create:
            (path / "uploads").mkdir(parents=True, exist_ok=True)
            (path / "results").mkdir(parents=True, exist_ok=True)
            os.utime(path)
        return path

    def session_lock(self, session_id: str) -> threading.Lock:
        """A per-session lock; the agent holds it for a whole turn (one worker process)."""
        self.session_dir(session_id, create=False)
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.Lock())

    def cleanup_expired(self, ttl_seconds: float, *, now: float | None = None) -> int:
        """Delete session directories not touched for ``ttl_seconds``; return how many."""
        now = time.time() if now is None else now
        removed = 0
        for path in self.sessions_dir.iterdir():
            if not path.is_dir() or not SESSION_ID_RE.match(path.name):
                continue
            if now - path.stat().st_mtime > ttl_seconds:
                shutil.rmtree(path, ignore_errors=True)
                with self._locks_guard:
                    self._locks.pop(path.name, None)
                removed += 1
        return removed

    # --- uploads --------------------------------------------------------------------

    def save_upload(self, session_id: str, filename: str, data: bytes) -> UploadInfo:
        """Check a CSV at file level (format, size, row cap, columns) and store it.

        Row-level problems are not checked here; each tool reports them per row.
        Raises UploadRejected with a code from ``goodware.data.validation``.
        """
        with heavy_call():
            try:
                raw = read_csv_bytes(data, max_bytes=self.max_upload_bytes)
                check_columns(raw, require_label=False)
            except FileValidationError as exc:
                raise UploadRejected(exc.issue.code, exc.issue.message) from None
            # Only the shape is kept: the parsed frame is dropped inside the heavy section.
            n_rows, has_label = len(raw), LABEL in raw.columns
            del raw
        if n_rows == 0:
            raise UploadRejected("empty_file", "The file has a header but no rows.")
        if n_rows > self.max_upload_rows:
            raise UploadRejected(
                "too_many_rows",
                f"The file has {n_rows:,} data rows; the limit is {self.max_upload_rows:,}.",
            )
        folder = self.session_dir(session_id) / "uploads"
        file_id = "f_" + secrets.token_hex(6)
        info = UploadInfo(
            file_id=file_id,
            filename=safe_filename(filename),
            rows=n_rows,
            has_label=has_label,
            size_bytes=len(data),
            uploaded_at=time.time(),
        )
        _atomic_write(folder / f"{file_id}.csv", data)
        _atomic_write(folder / f"{file_id}.json", json.dumps(info.to_dict()).encode())
        return info

    def _upload_path(self, session_id: str, file_id: str, suffix: str) -> Path:
        if not isinstance(file_id, str) or not FILE_ID_RE.match(file_id):
            raise StoreError("unknown_file", f"No uploaded file with id {str(file_id)[:40]!r}.")
        path = self.session_dir(session_id) / "uploads" / f"{file_id}{suffix}"
        if not path.is_file():
            raise StoreError(
                "unknown_file", f"No uploaded file with id {file_id!r} in this session."
            )
        return path

    def upload_info(self, session_id: str, file_id: str) -> UploadInfo:
        meta = json.loads(self._upload_path(session_id, file_id, ".json").read_text())
        return UploadInfo(**meta)

    def read_upload(self, session_id: str, file_id: str) -> bytes:
        return self._upload_path(session_id, file_id, ".csv").read_bytes()

    def list_uploads(self, session_id: str) -> list[UploadInfo]:
        folder = self.session_dir(session_id) / "uploads"
        infos = [
            UploadInfo(**json.loads(p.read_text()))
            for p in folder.glob("f_*.json")
            if FILE_ID_RE.match(p.stem)
        ]
        return sorted(infos, key=lambda i: i.uploaded_at)

    # --- results --------------------------------------------------------------------

    def save_result(self, session_id: str, summary: dict[str, Any], table_csv: str) -> str:
        """Store a summary dict and its per-row CSV; return the new ``result_id``."""
        folder = self.session_dir(session_id) / "results"
        result_id = "r_" + secrets.token_hex(6)
        _atomic_write(folder / f"{result_id}.csv", table_csv.encode())
        payload = {"result_id": result_id, "created_at": time.time(), **summary}
        _atomic_write(folder / f"{result_id}.json", json.dumps(payload).encode())
        return result_id

    def _result_path(self, session_id: str, result_id: str, suffix: str) -> Path:
        if not isinstance(result_id, str) or not RESULT_ID_RE.match(result_id):
            raise StoreError("unknown_result", f"No result with id {str(result_id)[:40]!r}.")
        path = self.session_dir(session_id) / "results" / f"{result_id}{suffix}"
        if not path.is_file():
            raise StoreError("unknown_result", f"No result with id {result_id!r} in this session.")
        return path

    def load_result(self, session_id: str, result_id: str) -> dict[str, Any]:
        return json.loads(self._result_path(session_id, result_id, ".json").read_text())

    def result_csv_path(self, session_id: str, result_id: str) -> Path:
        """Path of the per-row CSV, for a download route (``send_file``)."""
        return self._result_path(session_id, result_id, ".csv")

    # --- conversation history and activity -------------------------------------------

    def load_history(self, session_id: str) -> list[dict[str, Any]]:
        path = self.session_dir(session_id) / "history.json"
        if not path.is_file():
            return []
        return json.loads(path.read_text())

    def save_history(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        path = self.session_dir(session_id) / "history.json"
        _atomic_write(path, json.dumps(messages).encode())

    def append_activity(self, session_id: str, record: dict[str, Any]) -> None:
        path = self.session_dir(session_id) / "activity.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def load_activity(self, session_id: str, *, last: int | None = None) -> list[dict[str, Any]]:
        path = self.session_dir(session_id) / "activity.jsonl"
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        if last is not None:
            lines = lines[-last:]
        return [json.loads(line) for line in lines if line.strip()]

    # --- fault injection --------------------------------------------------------------

    def set_fail_next_tool(self, session_id: str, enabled: bool = True) -> None:
        """Arm (or disarm) a one-shot fault: the next dispatched tool call fails."""
        path = self.session_dir(session_id) / "fail_next_tool"
        if enabled:
            path.write_text("1")
        else:
            path.unlink(missing_ok=True)

    def fail_next_tool_armed(self, session_id: str) -> bool:
        return (self.session_dir(session_id) / "fail_next_tool").is_file()

    def consume_fail_next_tool(self, session_id: str) -> bool:
        """Return True exactly once after arming (removal is atomic)."""
        try:
            (self.session_dir(session_id) / "fail_next_tool").unlink()
        except FileNotFoundError:
            return False
        return True
