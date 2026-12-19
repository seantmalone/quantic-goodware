#!/usr/bin/env python3
"""Create (or update) the Render web service for the app, with auto-deploy OFF.

Run locally, once, by whoever owns the Render workspace:

    RENDER_API_KEY=... RENDER_OWNER_ID=tea-... ANTHROPIC_API_KEY=... \\
        python scripts/provision_render.py --write-env .env.render

What it does:

1. Looks for a service named ``--name`` (default ``goodware-agent``) in the workspace
   ``RENDER_OWNER_ID``. If there is none, creates it: a Docker web service on the free plan in
   Oregon, built from ``--repo`` / ``--branch`` with ``./Dockerfile``, health check
   ``/health``, ``autoDeployTrigger: off`` (deploys come only from CI after the tests pass).
   Render starts a first build of the branch's latest commit when a service is created.
2. Sets the environment variables (below) on the service, one ``PUT`` per variable.
3. Makes sure auto-deploy is off and the health check path is set (``PATCH``), reads the
   service back, asserts auto-deploy is off, and prints the service id and public URL.

Environment variables set on the service:

- secrets, taken from the local environment: ``ANTHROPIC_API_KEY`` (required unless
  ``--no-llm-key``), ``APP_ACCESS_TOKEN``, ``SECRET_KEY``, ``ADMIN_TOKEN``. When one of the
  last three is not set locally it is generated, but only when the service is new or with
  ``--rotate`` (an existing value is otherwise left alone). Generated values are written to
  the ``--write-env`` file (mode 600, ``KEY=value`` lines, existing keys replaced), never to
  stdout; ``--write-env`` is required whenever a value would be generated.
- plain values: ``LLM_MODEL`` (claude-sonnet-5-5), ``LLM_EFFORT`` (medium),
  ``AGENT_DAILY_CALL_CAP`` (400), ``TRUST_PROXY_HOPS`` (1); a local value overrides each.
  ``KEEP_ALIVE_URL`` is set to ``<service URL>/health`` with ``--keep-alive``, or from the
  local environment if set there.

Changing variables does not redeploy here: the next CI deploy (or a manual one) picks them up.

Exit codes: 0 done; 1 the service read back with auto-deploy on; 2 bad configuration or a
Render API error. Values of secrets are never printed.
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path
from typing import Any

from render_api import (
    ApiError,
    RenderClient,
    Transport,
    TransportError,
    auto_deploy_off,
    http_request,
)

DEFAULT_NAME = "goodware-agent"
DEFAULT_REPO = "https://github.com/seantmalone/quantic-goodware"
HEALTH_PATH = "/health"
SECRET_KEYS = ("ANTHROPIC_API_KEY", "APP_ACCESS_TOKEN", "SECRET_KEY", "ADMIN_TOKEN")
GENERATED = {
    "APP_ACCESS_TOKEN": lambda: secrets.token_urlsafe(32),
    "SECRET_KEY": lambda: secrets.token_hex(32),
    "ADMIN_TOKEN": lambda: secrets.token_urlsafe(32),
}
PLAIN_DEFAULTS = {
    "LLM_MODEL": "claude-sonnet-5-5",
    "LLM_EFFORT": "medium",
    "AGENT_DAILY_CALL_CAP": "400",
    "TRUST_PROXY_HOPS": "1",
}
EXIT_OK, EXIT_AUTODEPLOY_ON, EXIT_CONFIG = 0, 1, 2


class ConfigError(RuntimeError):
    pass


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create or update the Render web service (Docker, free plan, "
        "auto-deploy off) and its environment variables.",
        epilog="Environment: RENDER_API_KEY and RENDER_OWNER_ID (required); "
        f"{', '.join(SECRET_KEYS)}; {', '.join(PLAIN_DEFAULTS)}; KEEP_ALIVE_URL. "
        "Exit codes: 0 ok, 1 auto-deploy is on after the update, 2 configuration or API error.",
    )
    parser.add_argument("--name", default=DEFAULT_NAME, help="service name")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository URL")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--region", default="oregon")
    parser.add_argument("--plan", default="free")
    parser.add_argument(
        "--write-env", type=Path, help="file that receives generated secrets (KEY=value)"
    )
    parser.add_argument(
        "--rotate", action="store_true", help="generate new tokens even if the service exists"
    )
    parser.add_argument(
        "--keep-alive", action="store_true", help="set KEEP_ALIVE_URL to <service URL>/health"
    )
    parser.add_argument(
        "--no-llm-key", action="store_true", help="allow ANTHROPIC_API_KEY to be unset"
    )
    return parser.parse_args(argv)


def log(message: str) -> None:
    print(message, flush=True)


def service_spec(args: argparse.Namespace, owner_id: str, env_vars: dict[str, str]) -> dict:
    """The ``POST /v1/services`` body."""
    return {
        "type": "web_service",
        "name": args.name,
        "ownerId": owner_id,
        "repo": args.repo,
        "branch": args.branch,
        "autoDeployTrigger": "off",
        "envVars": [{"key": k, "value": v} for k, v in env_vars.items()],
        "serviceDetails": {
            "runtime": "docker",
            "plan": args.plan,
            "region": args.region,
            "numInstances": 1,
            "healthCheckPath": HEALTH_PATH,
            "envSpecificDetails": {"dockerfilePath": "./Dockerfile", "dockerContext": "."},
        },
    }


def collect_env(
    args: argparse.Namespace, env: dict[str, str], *, creating: bool
) -> tuple[dict[str, str], dict[str, str]]:
    """(variables to set on the service, generated secrets to write locally)."""
    values: dict[str, str] = {}
    generated: dict[str, str] = {}
    llm_key = env.get("ANTHROPIC_API_KEY", "").strip()
    if llm_key:
        values["ANTHROPIC_API_KEY"] = llm_key
    elif not args.no_llm_key:
        raise ConfigError("ANTHROPIC_API_KEY is not set (pass --no-llm-key to skip it)")
    for key, make in GENERATED.items():
        local = env.get(key, "").strip()
        if local:
            values[key] = local
        elif creating or args.rotate:
            generated[key] = values[key] = make()
    for key, default in PLAIN_DEFAULTS.items():
        values[key] = env.get(key, "").strip() or default
    if env.get("KEEP_ALIVE_URL", "").strip():
        values["KEEP_ALIVE_URL"] = env["KEEP_ALIVE_URL"].strip()
    if generated and args.write_env is None:
        raise ConfigError(
            f"{', '.join(generated)} would be generated: pass --write-env PATH to keep them"
        )
    return values, generated


def write_env_file(path: Path, values: dict[str, str]) -> None:
    """Add or replace ``KEY=value`` lines; the file is created with mode 600."""
    lines = path.read_text().splitlines() if path.exists() else []
    kept = [ln for ln in lines if ln.split("=", 1)[0].strip() not in values]
    kept += [f"{k}={v}" for k, v in values.items()]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")
    os.chmod(path, 0o600)


def public_url(service: dict[str, Any]) -> str | None:
    return (service.get("serviceDetails") or {}).get("url")


def provision(
    args: argparse.Namespace, env: dict[str, str], *, transport: Transport = http_request
) -> int:
    api_key = env.get("RENDER_API_KEY", "").strip()
    owner_id = env.get("RENDER_OWNER_ID", "").strip()
    if not api_key or not owner_id:
        raise ConfigError("RENDER_API_KEY and RENDER_OWNER_ID must both be set")
    client = RenderClient(api_key, transport=transport)

    existing = client.find_service(args.name, owner_id)
    values, generated = collect_env(args, env, creating=existing is None)
    if generated:  # write first, so a later API failure cannot lose the only copy
        write_env_file(args.write_env, generated)
        log(f"Generated {', '.join(generated)} -> written to {args.write_env}")

    if existing is None:
        log(f"Creating web service {args.name!r} ({args.repo}@{args.branch}, {args.plan})")
        created = client.create_service(service_spec(args, owner_id, values))
        service = created.get("service", created)
        service_id = service["id"]
        log(
            f"Created {service_id}; Render started its first build "
            f"(deploy {created.get('deployId')})"
        )
        log(f"Environment variables set at creation: {', '.join(values)}")
    else:
        service_id = existing["id"]
        log(f"Service {args.name!r} exists: {service_id}; updating it")
        for key, value in values.items():
            client.put_env_var(service_id, key, value)
        log(f"Environment variables set: {', '.join(values)}")
        untouched = [k for k in GENERATED if k not in values]
        if untouched:
            log(
                f"Left unchanged (not set locally; use --rotate to replace): {', '.join(untouched)}"
            )

    client.update_service(
        service_id,
        {"autoDeployTrigger": "off", "serviceDetails": {"healthCheckPath": HEALTH_PATH}},
    )
    service = client.get_service(service_id)
    url = public_url(service)
    if args.keep_alive and url:
        client.put_env_var(service_id, "KEEP_ALIVE_URL", f"{url.rstrip('/')}{HEALTH_PATH}")
        log("KEEP_ALIVE_URL set to the service's /health")

    if not auto_deploy_off(service):
        log(
            "::error::Auto-deploy is still ON for this service "
            f"(autoDeployTrigger={service.get('autoDeployTrigger')!r}, "
            f"autoDeploy={service.get('autoDeploy')!r}). Turn it off in the dashboard."
        )
        return EXIT_AUTODEPLOY_ON
    log("Auto-deploy: off (verified by reading the service back)")
    log(f"RENDER_SERVICE_ID={service_id}")
    log(f"DEPLOY_URL={url or '(not reported yet)'}")
    if service.get("dashboardUrl"):
        log(f"Dashboard: {service['dashboardUrl']}")
    return EXIT_OK


def main(argv: list[str] | None = None, env: dict[str, str] | None = None) -> int:
    args = parse_args(argv)
    env = dict(os.environ) if env is None else env
    try:
        return provision(args, env)
    except ConfigError as exc:
        log(f"error: {exc}")
    except (ApiError, TransportError) as exc:
        log(f"error: Render API: {exc}")
    return EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
