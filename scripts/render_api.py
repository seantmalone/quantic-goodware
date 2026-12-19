"""Small standard-library HTTP helpers shared by the deployment scripts.

``provision_render.py``, ``deploy_render.py`` and ``smoke_deployed.py`` import this module
from the same folder, so CI can run them with a bare Python and no installs. Every network
call goes through one ``Transport`` callable, which the unit tests replace with a stub.

Render API shapes follow https://api-docs.render.com (checked 2026-12-19):

- ``GET  /v1/services?name=..&ownerId=..``  -> ``[{"service": {...}, "cursor": ...}]``
- ``POST /v1/services``                     -> 201 ``{"service": {...}, "deployId": ...}``
- ``GET  /v1/services/{id}``                -> service (``autoDeploy`` "yes"/"no",
  ``autoDeployTrigger`` "commit"/"checksPass"/"off", ``serviceDetails.url``)
- ``PATCH /v1/services/{id}``               -> service
- ``PUT  /v1/services/{id}/env-vars/{key}`` ``{"value": ...}`` -> ``{"key", "value"}``
- ``POST /v1/services/{id}/deploys`` ``{"commitId": sha}`` -> 201 deploy (or 202 queued)
- ``GET  /v1/services/{id}/deploys/{deployId}`` -> deploy (``status``, ``commit.id``)
- ``GET  /v1/services/{id}/deploys?limit=..`` -> ``[{"deploy": {...}, "cursor": ...}]``
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

API_BASE = "https://api.render.com/v1"
USER_AGENT = "goodware-deploy-scripts/1.0"

DEPLOY_LIVE = "live"
DEPLOY_FAILED = {"build_failed", "update_failed", "canceled", "pre_deploy_failed", "deactivated"}
DEPLOY_PENDING = {
    "created",
    "queued",
    "build_in_progress",
    "update_in_progress",
    "pre_deploy_in_progress",
}


@dataclass
class Response:
    status: int
    body: Any = None  # parsed JSON, or the raw text when the body is not JSON
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


class TransportError(RuntimeError):
    """The request never got an HTTP response (DNS, refused connection, timeout)."""


class ApiError(RuntimeError):
    """The Render API answered with an unexpected status."""

    def __init__(self, what: str, response: Response):
        self.response = response
        super().__init__(f"{what}: HTTP {response.status} {describe(response.body)}")


Transport = Callable[..., Response]


def http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    timeout: float = 30.0,
) -> Response:
    """One HTTP request; HTTP error statuses are returned, not raised."""
    data = None
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
    if json_body is not None:
        data = json.dumps(json_body).encode()
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return _response(resp.status, resp.read(), dict(resp.headers))
    except urllib.error.HTTPError as exc:
        return _response(exc.code, exc.read(), dict(exc.headers or {}))
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise TransportError(f"{method} {_safe_url(url)} failed: {reason}") from None


def _response(status: int, raw: bytes, headers: dict[str, str]) -> Response:
    text = raw.decode("utf-8", errors="replace")
    try:
        body: Any = json.loads(text) if text.strip() else None
    except ValueError:
        body = text
    return Response(status, body, headers)


def _safe_url(url: str) -> str:
    """The URL without its query string (a query could carry a token)."""
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def describe(body: Any, limit: int = 300) -> str:
    """A short, single-line description of an error body for logs."""
    if isinstance(body, dict):
        for key in ("message", "error"):
            value = body.get(key)
            if isinstance(value, dict):
                value = value.get("message") or value.get("code")
            if value:
                return str(value)[:limit]
    if body is None:
        return ""
    return " ".join(str(body).split())[:limit]


class RenderClient:
    """The handful of Render API calls the scripts need."""

    def __init__(self, api_key: str, transport: Transport = http_request, base: str = API_BASE):
        if not api_key:
            raise ValueError("RENDER_API_KEY is empty")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._transport = transport
        self._base = base.rstrip("/")

    def _call(self, method: str, path: str, what: str, *, expect=(200,), **kwargs) -> Response:
        response = self._transport(
            method, f"{self._base}{path}", headers=dict(self._headers), **kwargs
        )
        if response.status not in expect:
            raise ApiError(what, response)
        return response

    # services
    def find_service(self, name: str, owner_id: str) -> dict[str, Any] | None:
        query = urllib.parse.urlencode({"name": name, "ownerId": owner_id, "limit": 100})
        response = self._call("GET", f"/services?{query}", "list services")
        for item in response.body or []:
            service = item.get("service", item) if isinstance(item, dict) else None
            if isinstance(service, dict) and service.get("name") == name:
                return service
        return None

    def get_service(self, service_id: str) -> dict[str, Any]:
        return self._call("GET", f"/services/{_q(service_id)}", "get service").body

    def create_service(self, spec: dict[str, Any]) -> dict[str, Any]:
        response = self._call("POST", "/services", "create service", expect=(201,), json_body=spec)
        return response.body

    def update_service(self, service_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        path = f"/services/{_q(service_id)}"
        return self._call("PATCH", path, "update service", json_body=patch).body

    def put_env_var(self, service_id: str, key: str, value: str) -> None:
        path = f"/services/{_q(service_id)}/env-vars/{_q(key)}"
        self._call("PUT", path, f"set env var {key}", json_body={"value": value})

    # deploys
    def trigger_deploy(self, service_id: str, commit: str) -> dict[str, Any] | None:
        """Start a build and deploy of exactly ``commit``; None if Render only queued it."""
        response = self._call(
            "POST",
            f"/services/{_q(service_id)}/deploys",
            "trigger deploy",
            expect=(201, 202),
            json_body={"commitId": commit, "clearCache": "do_not_clear"},
        )
        body = response.body
        return body if isinstance(body, dict) and body.get("id") else None

    def get_deploy(self, service_id: str, deploy_id: str) -> dict[str, Any]:
        path = f"/services/{_q(service_id)}/deploys/{_q(deploy_id)}"
        return self._call("GET", path, "get deploy").body

    def find_deploy_for_commit(self, service_id: str, commit: str) -> dict[str, Any] | None:
        """The newest deploy of ``commit`` among the service's latest 20 deploys."""
        response = self._call("GET", f"/services/{_q(service_id)}/deploys?limit=20", "list deploys")
        for item in response.body or []:
            deploy = item.get("deploy", item) if isinstance(item, dict) else None
            if isinstance(deploy, dict) and (deploy.get("commit") or {}).get("id") == commit:
                return deploy
        return None


def _q(value: str) -> str:
    return urllib.parse.quote(str(value), safe="")


def auto_deploy_off(service: dict[str, Any]) -> bool:
    """True when the service will not deploy by itself on a push."""
    trigger = service.get("autoDeployTrigger")
    if trigger is not None:
        return trigger == "off"
    return service.get("autoDeploy") == "no"


class Clock:
    """Injectable time source so tests can run polling loops instantly."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
