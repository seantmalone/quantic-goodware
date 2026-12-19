"""Flask web application: chat page, JSON API, result views, access gate and /health.

Start it with gunicorn (``gunicorn.conf.py`` at the repo root) using ``wsgi:app`` or the
factory string ``goodware.web:create_app()``.
"""

from .app import UnconfiguredChatModel, create_app
from .settings import ConfigurationError, WebSettings, settings_from_env

__all__ = [
    "ConfigurationError",
    "UnconfiguredChatModel",
    "WebSettings",
    "create_app",
    "settings_from_env",
]
