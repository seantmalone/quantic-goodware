"""Gunicorn settings for the web app: ``gunicorn -c gunicorn.conf.py wsgi:app``.

One worker process (so the in-memory rate limiter, per-session locks and the daily AI-call
counter are shared by every request) with several threads, because each chat request waits
on the AI model for up to a couple of minutes. No access log: request lines are written by
the app itself without query strings, so the ?access= token never reaches a log.
"""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = 1
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "8"))
timeout = 300
graceful_timeout = 30
keepalive = 5
accesslog = None
errorlog = "-"
loglevel = "info"
