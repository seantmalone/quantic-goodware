"""The shared-token access gate.

A grader opens ``/?access=<token>`` once; the app answers with a redirect to the same URL
without the token and sets an HttpOnly cookie. The cookie holds an HMAC of the token keyed
with ``SECRET_KEY`` (never the token itself), so rotating either value logs everyone out.
API clients may instead send ``Authorization: Bearer <token>``. Comparisons are constant-time.
"""

from __future__ import annotations

import hashlib
import hmac
from urllib.parse import urlencode

from flask import Request

COOKIE_NAME = "gw_access"
QUERY_PARAM = "access"


def _digest(secret_key: str, token: str) -> str:
    return hmac.new(secret_key.encode(), b"access:" + token.encode(), hashlib.sha256).hexdigest()


def token_matches(expected: str, supplied: str | None) -> bool:
    if not supplied:
        return False
    return hmac.compare_digest(expected.encode(), supplied.strip().encode())


def cookie_value(secret_key: str, token: str) -> str:
    return _digest(secret_key, token)


def cookie_valid(secret_key: str, token: str, value: str | None) -> bool:
    if not value:
        return False
    return hmac.compare_digest(_digest(secret_key, token).encode(), value.encode())


def bearer_token(request: Request) -> str | None:
    header = request.headers.get("Authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return None
    return value.strip()


def is_authorised(request: Request, *, secret_key: str, token: str) -> bool:
    if cookie_valid(secret_key, token, request.cookies.get(COOKIE_NAME)):
        return True
    return token_matches(token, bearer_token(request))


def url_without_token(request: Request) -> str:
    """The current path and query string with the access parameter removed."""
    kept = [(k, v) for k, v in request.args.items(multi=True) if k != QUERY_PARAM]
    return request.path + (f"?{urlencode(kept)}" if kept else "")


def safe_next(value: str | None) -> str:
    """A local path to return to after the access form (no open redirects)."""
    if not value or not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    return value
