#!/usr/bin/env python3
"""Deploy one exact commit to the Render web service and wait until it serves traffic.

Used by the ``deploy`` job in ``.github/workflows/ci.yml`` (which runs only after lint, tests
and the container check passed for that commit):

    RENDER_API_KEY=... RENDER_SERVICE_ID=srv-... DEPLOY_URL=https://....onrender.com \\
        python scripts/deploy_render.py --sha "$GITHUB_SHA"

Steps:

1. ``POST /v1/services/{id}/deploys`` with ``{"commitId": SHA}`` (build and deploy that commit).
2. Poll the deploy until its status is ``live`` (success) or a failure status
   (``build_failed``, ``update_failed``, ``pre_deploy_failed``, ``canceled``,
   ``deactivated``), up to ``--timeout`` seconds.
3. Poll ``DEPLOY_URL/health`` until ``git_commit`` equals SHA (the free tier may also need to
   wake up), up to ``--health-timeout`` seconds.

Exit codes: 0 deployed and serving SHA; 1 the deploy failed; 2 bad configuration or a Render
API error; 3 timed out waiting for the deploy; 4 ``/health`` never reported SHA.

Standard library only. The API key is read from the environment and never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any

from render_api import (
    DEPLOY_FAILED,
    DEPLOY_LIVE,
    ApiError,
    Clock,
    RenderClient,
    Transport,
    TransportError,
    http_request,
)

EXIT_OK, EXIT_FAILED, EXIT_CONFIG, EXIT_TIMEOUT, EXIT_HEALTH = 0, 1, 2, 3, 4


@dataclass
class Options:
    sha: str
    service_id: str
    url: str
    timeout: float = 900.0
    health_timeout: float = 300.0
    interval: float = 10.0


def parse_args(argv: list[str] | None, env: dict[str, str]) -> Options:
    parser = argparse.ArgumentParser(
        description="Deploy an exact commit to Render and wait until /health reports it.",
        epilog="Environment: RENDER_API_KEY (required, never printed), RENDER_SERVICE_ID, "
        "DEPLOY_URL, GITHUB_SHA. Exit codes: 0 ok, 1 deploy failed, 2 configuration or API "
        "error, 3 deploy timed out, 4 /health did not report the commit.",
    )
    parser.add_argument("--sha", default=env.get("GITHUB_SHA"), help="full commit SHA to deploy")
    parser.add_argument("--service-id", default=env.get("RENDER_SERVICE_ID"))
    parser.add_argument("--url", default=env.get("DEPLOY_URL"), help="public base URL")
    parser.add_argument("--timeout", type=float, default=900.0, help="deploy wait (s)")
    parser.add_argument("--health-timeout", type=float, default=300.0, help="/health wait (s)")
    parser.add_argument("--interval", type=float, default=10.0, help="poll interval (s)")
    args = parser.parse_args(argv)
    missing = [
        name
        for name, value in (
            ("--sha / GITHUB_SHA", args.sha),
            ("--service-id / RENDER_SERVICE_ID", args.service_id),
            ("--url / DEPLOY_URL", args.url),
        )
        if not value
    ]
    if missing:
        parser.error(f"missing {', '.join(missing)}")
    if len(args.sha) != 40:
        parser.error("--sha must be a full 40-character commit SHA")
    return Options(
        sha=args.sha,
        service_id=args.service_id,
        url=args.url.rstrip("/"),
        timeout=args.timeout,
        health_timeout=args.health_timeout,
        interval=args.interval,
    )


def log(message: str) -> None:
    print(message, flush=True)


def wait_for_deploy(
    client: RenderClient, opts: Options, deploy: dict[str, Any] | None, clock: Clock
) -> int:
    deadline = clock.now() + opts.timeout
    last_status = None
    while True:
        if deploy is None:  # Render queued the request without returning the deploy yet
            deploy = client.find_deploy_for_commit(opts.service_id, opts.sha)
        if deploy is not None:
            status = deploy.get("status")
            if status != last_status:
                log(f"deploy {deploy.get('id')}: {status}")
                last_status = status
            commit = (deploy.get("commit") or {}).get("id")
            if commit and commit != opts.sha:
                log(f"::error::Render is deploying commit {commit}, not {opts.sha}")
                return EXIT_FAILED
            if status == DEPLOY_LIVE:
                return EXIT_OK
            if status in DEPLOY_FAILED:
                log(
                    f"::error::Render deploy {deploy.get('id')} ended with status '{status}'. "
                    "See the deploy log in the Render dashboard."
                )
                return EXIT_FAILED
        if clock.now() >= deadline:
            log(
                f"::error::Timed out after {opts.timeout:.0f}s waiting for the deploy "
                f"(last status: {last_status or 'not found'})"
            )
            return EXIT_TIMEOUT
        clock.sleep(opts.interval)
        if deploy is not None:
            deploy = client.get_deploy(opts.service_id, deploy["id"])


def wait_for_health(opts: Options, transport: Transport, clock: Clock) -> int:
    deadline = clock.now() + opts.health_timeout
    seen = None
    while True:
        try:
            response = transport("GET", f"{opts.url}/health", timeout=30)
            body = response.body if isinstance(response.body, dict) else {}
            seen = body.get("git_commit") if response.ok else f"HTTP {response.status}"
            if response.ok and body.get("status") == "ok" and seen == opts.sha:
                log(f"/health reports commit {opts.sha} (model {body.get('model_version')})")
                return EXIT_OK
        except TransportError as exc:
            seen = str(exc)
        if clock.now() >= deadline:
            log(
                f"::error::/health did not report {opts.sha} within "
                f"{opts.health_timeout:.0f}s (last seen: {seen})"
            )
            return EXIT_HEALTH
        clock.sleep(opts.interval)


def run(
    opts: Options,
    api_key: str,
    *,
    transport: Transport = http_request,
    clock: Clock | None = None,
) -> int:
    clock = clock or Clock()
    client = RenderClient(api_key, transport=transport)
    try:
        log(f"Triggering a Render deploy of {opts.sha} for service {opts.service_id}")
        deploy = client.trigger_deploy(opts.service_id, opts.sha)
        code = wait_for_deploy(client, opts, deploy, clock)
    except (ApiError, TransportError) as exc:
        log(f"::error::Render API: {exc}")
        return EXIT_CONFIG
    if code != EXIT_OK:
        return code
    log(f"Deploy is live; waiting for {opts.url}/health to report the commit")
    return wait_for_health(opts, transport, clock)


def summary(opts: Options, code: int) -> str:
    outcome = {
        EXIT_OK: "live, /health reports the commit",
        EXIT_FAILED: "deploy failed",
        EXIT_CONFIG: "configuration or Render API error",
        EXIT_TIMEOUT: "timed out waiting for the deploy",
        EXIT_HEALTH: "/health did not report the commit",
    }[code]
    return f"### Deploy\n\nCommit `{opts.sha}` → Render: **{outcome}**\n"


def main(argv: list[str] | None = None, env: dict[str, str] | None = None) -> int:
    env = dict(os.environ) if env is None else env
    opts = parse_args(argv, env)
    api_key = env.get("RENDER_API_KEY", "")
    if not api_key:
        log("::error::RENDER_API_KEY is not set")
        return EXIT_CONFIG
    code = run(opts, api_key)
    if env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(summary(opts, code))
    return code


if __name__ == "__main__":
    sys.exit(main())
