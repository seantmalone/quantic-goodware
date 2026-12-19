"""Flask application factory.

``create_app()`` wires the production model, the session store, the tool dispatcher and the
agent behind the routes in ``routes.py``. Everything external can be injected, so tests run
with ``FakeModel`` and ``ScriptedChatModel``:

    create_app(env={...}, model=FakeModel(), chat_model=ScriptedChatModel(...), testing=True)

Background threads (the session sweep and, if ``KEEP_ALIVE_URL`` is set, the keep-alive
ping) start unless ``testing`` is true; ``background`` overrides that.

In production (not testing, ``FLASK_DEBUG`` unset) the factory refuses to start without
``APP_ACCESS_TOKEN`` and ``SECRET_KEY``, and loads the model with
``goodware.ml.artifact.load_production()``; a model that cannot be loaded stops startup.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from flask import Flask, Response, g, jsonify, make_response, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from goodware.agent import (
    Agent,
    AgentConfig,
    ChatModel,
    ChatModelError,
    ChatResponse,
    DailyCallCounter,
    agent_config_from_env,
    llm_settings_from_env,
)
from goodware.tools import PredictiveModel, SessionStore, ToolDispatcher

from .ratelimit import RateLimiter
from .settings import ConfigurationError, WebSettings, settings_from_env

log = logging.getLogger("goodware.web")

EXTENSION_KEY = "goodware"
SESSION_COOKIE = "gw_session"
NON_UPLOAD_MAX_BYTES = 2 * 1024 * 1024  # JSON bodies: a pasted record can be ~100 KB
MULTIPART_OVERHEAD = 256 * 1024

CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "font-src 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "object-src 'none'",
    ]
)


class UnconfiguredChatModel:
    """Stands in when no API key is set: every chat turn reports that clearly."""

    def create(self, **_: Any) -> ChatResponse:
        raise ChatModelError(
            "not_configured",
            "The AI model is not configured on this server (no API key is set).",
        )


@dataclass
class WebContext:
    settings: WebSettings
    store: SessionStore
    model: PredictiveModel
    dispatcher: ToolDispatcher
    agent: Agent
    limiter: RateLimiter
    llm_configured: bool
    llm_model: str | None
    production: bool
    started_at: str


def context() -> WebContext:
    from flask import current_app

    return current_app.extensions[EXTENSION_KEY]


def session_tag(session_id: str | None) -> str | None:
    """A short non-reversible tag for logs (the session id itself is a credential)."""
    if not session_id:
        return None
    return hashlib.sha256(session_id.encode()).hexdigest()[:10]


class _RedactAccessToken(logging.Filter):
    """Keeps ``?access=<token>`` out of the development server's access log."""

    _pattern = re.compile(r"(access=)[^&\s\"]+")

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            record.args = tuple(
                self._pattern.sub(r"\1[redacted]", a) if isinstance(a, str) else a
                for a in (record.args if isinstance(record.args, tuple) else (record.args,))
            )
        if isinstance(record.msg, str):
            record.msg = self._pattern.sub(r"\1[redacted]", record.msg)
        return True


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
    logging.getLogger("goodware").setLevel(logging.INFO)
    werkzeug_log = logging.getLogger("werkzeug")
    if not any(isinstance(f, _RedactAccessToken) for f in werkzeug_log.filters):
        werkzeug_log.addFilter(_RedactAccessToken())


def _load_production_model() -> PredictiveModel:
    try:
        from goodware.ml.artifact import load_production  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ConfigurationError(
            f"The production model loader is not available ({exc}); "
            "pass model=... to create_app() for local runs."
        ) from exc
    try:
        return load_production()
    except Exception as exc:
        raise ConfigurationError(f"The production model could not be loaded: {exc}") from exc


def create_app(
    *,
    env: Mapping[str, str] | None = None,
    model: PredictiveModel | None = None,
    chat_model: ChatModel | None = None,
    testing: bool = False,
    settings: WebSettings | None = None,
    agent_config: AgentConfig | None = None,
    background: bool | None = None,
) -> Flask:
    env = os.environ if env is None else env
    settings = settings or settings_from_env(env)
    production = not testing and not settings.debug
    _configure_logging()

    if production:
        missing = [
            name
            for name, value in (
                ("APP_ACCESS_TOKEN", settings.access_token),
                ("SECRET_KEY", settings.secret_key),
            )
            if not value
        ]
        if missing:
            raise ConfigurationError(
                f"Refusing to start in production mode without {', '.join(missing)}. "
                "Set them, or run with FLASK_DEBUG=1 for local development."
            )
    elif not settings.access_token:
        log.warning("APP_ACCESS_TOKEN is not set: the access gate is OFF (debug/testing only)")

    app = Flask(__name__)
    app.testing = testing
    app.config.update(
        SECRET_KEY=settings.secret_key or secrets.token_hex(32),
        SESSION_COOKIE_NAME=SESSION_COOKIE,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=production,
        PERMANENT_SESSION_LIFETIME=timedelta(seconds=max(settings.session_ttl_seconds, 60)),
        MAX_CONTENT_LENGTH=settings.upload_max_bytes + MULTIPART_OVERHEAD,
    )
    app.json.sort_keys = False  # type: ignore[attr-defined]
    if settings.trust_proxy_hops:
        hops = settings.trust_proxy_hops
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=hops, x_proto=hops)  # type: ignore[method-assign]

    model = model if model is not None else _load_production_model()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    store = SessionStore(
        settings.data_dir,
        max_upload_bytes=settings.upload_max_bytes,
        max_upload_rows=settings.upload_max_rows,
    )
    dispatcher = ToolDispatcher(model, store, examples_dir=settings.resolved_examples_dir)
    llm_configured = chat_model is not None or settings.llm_key_configured
    if chat_model is None:
        chat_model = (
            llm_settings_from_env(env).chat_model()
            if settings.llm_key_configured
            else UnconfiguredChatModel()
        )
    config = agent_config or agent_config_from_env(env)
    counter = DailyCallCounter(settings.data_dir / "usage.json", config.daily_model_call_cap)
    agent = Agent(chat_model, dispatcher, store, config=config, counter=counter)

    app.extensions[EXTENSION_KEY] = WebContext(
        settings=settings,
        store=store,
        model=model,
        dispatcher=dispatcher,
        agent=agent,
        limiter=RateLimiter(),
        llm_configured=llm_configured,
        llm_model=(llm_settings_from_env(env).model if settings.llm_key_configured else None),
        production=production,
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )

    from .routes import bp

    app.register_blueprint(bp)
    _install_hooks(app)
    start_threads = not testing if background is None else background
    if start_threads:
        _start_background(store, settings)
    log.info(
        "app_start %s",
        json.dumps(
            {
                "production": production,
                "model_version": model.info.model_version,
                "git_commit": settings.git_sha,
                "llm_configured": llm_configured,
                "access_gate": bool(settings.access_token),
            }
        ),
    )
    return app


def wants_json() -> bool:
    if request.path.startswith("/api/") or request.path == "/health":
        return True
    best = request.accept_mimetypes.best_match(["text/html", "application/json"])
    return best == "application/json"


def error_response(status: int, code: str, message: str, **extra: Any) -> Response:
    """A structured error: JSON for API callers, a small HTML page for browsers."""
    if wants_json():
        body = {"ok": False, "error": {"code": code, "message": message, **extra}}
        response = jsonify(body)
    else:
        response = make_response(
            render_template("error.html", status=status, code=code, message=message)
        )
    response.status_code = status
    return response


def _install_hooks(app: Flask) -> None:
    from .routes import enforce_access

    @app.before_request
    def _before():
        g.started = time.perf_counter()
        if request.path != "/api/upload":
            request.max_content_length = NON_UPLOAD_MAX_BYTES
        return enforce_access()

    @app.after_request
    def _after(response):
        h = response.headers
        h.setdefault("Content-Security-Policy", CSP)
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("Referrer-Policy", "no-referrer")
        h.setdefault("X-Frame-Options", "DENY")
        h.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if context().production:
            h.setdefault("Strict-Transport-Security", "max-age=31536000")
        if not request.path.startswith("/static/"):
            h.setdefault("Cache-Control", "no-store")
            log.info(
                "request %s",
                json.dumps(
                    {
                        "method": request.method,
                        "path": request.path,  # never the query string (it may hold a token)
                        "status": response.status_code,
                        "duration_ms": int((time.perf_counter() - g.get("started", 0)) * 1000),
                        "session": session_tag(g.get("session_id")),
                    }
                ),
            )
        return response

    @app.errorhandler(HTTPException)
    def _http_error(exc: HTTPException):
        status = exc.code or 500
        if status == 413:
            limit = context().settings.upload_max_bytes
            return error_response(
                413,
                "file_too_large",
                f"The request is too large. Uploads are limited to {limit:,} bytes.",
            )
        names = {404: "not_found", 405: "method_not_allowed", 400: "bad_request"}
        return error_response(status, names.get(status, "http_error"), exc.description or "")

    @app.errorhandler(Exception)
    def _unexpected(exc: Exception):
        log.exception("unhandled_error path=%s", request.path)
        return error_response(500, "internal_error", "Something went wrong on the server.")

    @app.template_filter("pct")
    def _pct(value: Any) -> str:
        try:
            return f"{float(value) * 100:.2f}%"
        except (TypeError, ValueError):
            return "—"

    @app.template_filter("ts")
    def _ts(value: Any) -> str:
        try:
            return datetime.fromtimestamp(float(value), UTC).strftime("%Y-%m-%d %H:%M UTC")
        except (TypeError, ValueError, OverflowError):
            return ""

    @app.context_processor
    def _template_globals():
        ctx = context()
        return {
            "model_version": ctx.model.info.model_version,
            "model_name": ctx.model.info.model_name,
        }


def _start_background(store: SessionStore, settings: WebSettings) -> None:
    def sweep() -> None:
        while True:
            try:
                removed = store.cleanup_expired(settings.session_ttl_seconds)
                if removed:
                    log.info("session_sweep %s", json.dumps({"removed": removed}))
            except Exception:
                log.exception("session_sweep failed")
            time.sleep(max(settings.sweep_interval_seconds, 30))

    threading.Thread(target=sweep, name="session-sweep", daemon=True).start()

    if settings.keep_alive_url:
        url = settings.keep_alive_url

        def keep_alive() -> None:
            while True:
                time.sleep(settings.keep_alive_interval_seconds)
                try:
                    with urllib.request.urlopen(url, timeout=15) as resp:  # noqa: S310
                        log.info("keep_alive %s", json.dumps({"status": resp.status}))
                except Exception as exc:
                    log.warning("keep_alive failed: %s", type(exc).__name__)

        threading.Thread(target=keep_alive, name="keep-alive", daemon=True).start()
