"""Web-application settings, read once from environment variables.

Every variable, its default, and whether production needs it:

=============================  ==========================================  ===============
Variable                       Default                                     Production
=============================  ==========================================  ===============
``APP_ACCESS_TOKEN``           unset (gate off in debug/testing only)      required
``SECRET_KEY``                 random per process in debug/testing         required
``ANTHROPIC_API_KEY``          unset (chat replies with a clear error)     required for chat
``ADMIN_TOKEN``                unset (fault route answers 404)             optional
``DATA_DIR``                   a new temporary directory                   optional
``SAMPLES_DIR``                ``<repo>/samples`` (or ``./samples``)       optional
``EXAMPLES_DIR``               same as ``SAMPLES_DIR``                     optional
``SESSION_TTL_SECONDS``        21600 (6 hours idle)                        optional
``SESSION_SWEEP_SECONDS``      600                                         optional
``MAX_MESSAGE_CHARS``          8000                                        optional
``UPLOAD_MAX_BYTES``           20 MB (the store's cap)                     optional
``UPLOAD_MAX_ROWS``            10000 (the store's cap)                     optional
``RATE_CHAT_PER_MIN``          10 per session                              optional
``RATE_CHAT_IP_PER_MIN``       30 per client IP                            optional
``RATE_UPLOAD_PER_MIN``        20 per session (uploads, records,           optional
                               samples and /api/predict)
``RATE_UPLOAD_IP_PER_MIN``     60 per client IP                            optional
``TRUST_PROXY_HOPS``           0 (set 1 behind one reverse proxy)          recommended
``GIT_SHA``                    ``RENDER_GIT_COMMIT``, else ``dev``         set by Render
``KEEP_ALIVE_URL``             unset (no self-ping)                        optional
``FLASK_DEBUG``                unset (production mode)                     must be unset
=============================  ==========================================  ===============

The agent's own variables (``LLM_*``, ``AGENT_*``) are read by ``goodware.agent.config``.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from goodware.data.validation import DEFAULT_MAX_BYTES, DEFAULT_MAX_ROWS

REPO_ROOT = Path(__file__).resolve().parents[3]


class ConfigurationError(RuntimeError):
    """The app cannot start safely with the given environment."""


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _default_samples_dir() -> Path:
    candidate = REPO_ROOT / "samples"
    return candidate if candidate.is_dir() else Path.cwd() / "samples"


@dataclass(frozen=True)
class WebSettings:
    access_token: str | None = None
    secret_key: str | None = None
    admin_token: str | None = None
    llm_key_configured: bool = False
    data_dir: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="goodware-")))
    samples_dir: Path = field(default_factory=_default_samples_dir)
    examples_dir: Path | None = None
    session_ttl_seconds: int = 6 * 3600
    sweep_interval_seconds: int = 600
    max_message_chars: int = 8000
    max_attachments: int = 5
    upload_max_bytes: int = DEFAULT_MAX_BYTES
    upload_max_rows: int = DEFAULT_MAX_ROWS
    rate_chat_per_min: int = 10
    rate_chat_ip_per_min: int = 30
    rate_upload_per_min: int = 20
    rate_upload_ip_per_min: int = 60
    trust_proxy_hops: int = 0
    git_sha: str = "dev"
    keep_alive_url: str | None = None
    keep_alive_interval_seconds: int = 600
    debug: bool = False

    @property
    def resolved_examples_dir(self) -> Path:
        return self.examples_dir or self.samples_dir


def settings_from_env(env: Mapping[str, str] = os.environ) -> WebSettings:
    def text(name: str) -> str | None:
        value = env.get(name, "").strip()
        return value or None

    def integer(name: str, default: int) -> int:
        raw = text(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            raise ConfigurationError(f"{name} must be an integer") from None
        if value < 0:
            raise ConfigurationError(f"{name} must not be negative")
        return value

    d = WebSettings.__dataclass_fields__
    data_dir = text("DATA_DIR")
    samples_dir = text("SAMPLES_DIR")
    examples_dir = text("EXAMPLES_DIR")
    kwargs: dict[str, object] = {
        "access_token": text("APP_ACCESS_TOKEN"),
        "secret_key": text("SECRET_KEY"),
        "admin_token": text("ADMIN_TOKEN"),
        "llm_key_configured": bool(text("ANTHROPIC_API_KEY")),
        "examples_dir": Path(examples_dir) if examples_dir else None,
        "git_sha": text("GIT_SHA") or text("RENDER_GIT_COMMIT") or "dev",
        "keep_alive_url": text("KEEP_ALIVE_URL"),
        "debug": _truthy(env.get("FLASK_DEBUG")),
    }
    if data_dir:
        kwargs["data_dir"] = Path(data_dir)
    if samples_dir:
        kwargs["samples_dir"] = Path(samples_dir)
    for name, var in [
        ("session_ttl_seconds", "SESSION_TTL_SECONDS"),
        ("sweep_interval_seconds", "SESSION_SWEEP_SECONDS"),
        ("max_message_chars", "MAX_MESSAGE_CHARS"),
        ("upload_max_bytes", "UPLOAD_MAX_BYTES"),
        ("upload_max_rows", "UPLOAD_MAX_ROWS"),
        ("rate_chat_per_min", "RATE_CHAT_PER_MIN"),
        ("rate_chat_ip_per_min", "RATE_CHAT_IP_PER_MIN"),
        ("rate_upload_per_min", "RATE_UPLOAD_PER_MIN"),
        ("rate_upload_ip_per_min", "RATE_UPLOAD_IP_PER_MIN"),
        ("trust_proxy_hops", "TRUST_PROXY_HOPS"),
    ]:
        kwargs[name] = integer(var, d[name].default)  # type: ignore[arg-type]
    return WebSettings(**kwargs)  # type: ignore[arg-type]
