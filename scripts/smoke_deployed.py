#!/usr/bin/env python3
"""Smoke-test a running goodware app: the deployed service, or a local container.

    DEPLOY_URL=https://....onrender.com APP_ACCESS_TOKEN=... \\
        python scripts/smoke_deployed.py --expect-commit "$GITHUB_SHA" --require-predict

Checks (no AI-model call, so it costs nothing):

1. ``GET /health`` answers 200 with ``status: ok``, a model version, and ``git_commit`` equal
   to ``--expect-commit`` when one is given. With ``--wait`` the first request is retried
   until the app answers (container start-up, or a free-tier service waking up).
2. ``POST /api/predict`` without credentials is refused with 401 (the access gate is on).
3. With ``APP_ACCESS_TOKEN`` set: ``POST /api/predict`` with
   ``{"record_ref": "example:malware_example"}`` returns a prediction from the model
   (``predicted_class`` malware/goodware, a score in [0, 1], the same model version as
   /health). Without a token this check is skipped, unless ``--require-predict`` makes that a
   failure; ``--skip-predict`` leaves it out.

Writes a markdown table to ``$GITHUB_STEP_SUMMARY`` when that is set. Exit codes: 0 every
check passed; 1 a check failed; 2 bad arguments. The token is never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any

from render_api import Clock, Response, Transport, TransportError, describe, http_request

EXAMPLE_REF = "example:malware_example"
EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2


@dataclass
class Check:
    name: str
    status: str  # "pass", "fail" or "skip"
    detail: str


def parse_args(argv: list[str] | None, env: dict[str, str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-deployment smoke test: /health, the access gate and one prediction.",
        epilog="Environment: DEPLOY_URL (default for --url), APP_ACCESS_TOKEN (optional, "
        "never printed), GITHUB_STEP_SUMMARY. Exit codes: 0 all checks passed, 1 a check "
        "failed, 2 bad arguments.",
    )
    parser.add_argument("--url", default=env.get("DEPLOY_URL"), help="base URL of the app")
    parser.add_argument("--expect-commit", help="commit SHA that /health must report")
    parser.add_argument(
        "--wait", type=float, default=0.0, help="retry /health for up to this many seconds"
    )
    parser.add_argument("--interval", type=float, default=3.0, help="retry interval (s)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--require-predict", action="store_true", help="fail if APP_ACCESS_TOKEN is not set"
    )
    group.add_argument("--skip-predict", action="store_true", help="leave out the prediction")
    parser.add_argument("--title", default="Smoke test", help="heading in the run summary")
    args = parser.parse_args(argv)
    if not args.url:
        parser.error("missing --url / DEPLOY_URL")
    args.url = args.url.rstrip("/")
    return args


def get_health(url: str, transport: Transport, clock: Clock, wait: float, interval: float):
    deadline = clock.now() + wait
    while True:
        try:
            response = transport("GET", f"{url}/health", timeout=30)
            if response.ok or clock.now() >= deadline:
                return response
        except TransportError:
            if clock.now() >= deadline:
                raise
        clock.sleep(interval)


def check_health(response: Response, expect_commit: str | None) -> tuple[Check, dict[str, Any]]:
    body = response.body if isinstance(response.body, dict) else {}
    problems = []
    if response.status != 200:
        problems.append(f"HTTP {response.status}")
    if body.get("status") != "ok":
        problems.append(f"status {body.get('status')!r}")
    if not body.get("model_version"):
        problems.append("no model_version")
    commit = body.get("git_commit")
    if expect_commit and commit != expect_commit:
        problems.append(f"git_commit {commit!r} != expected {expect_commit!r}")
    if problems:
        return Check("/health", "fail", "; ".join(problems)), body
    detail = f"status ok, commit `{commit}`, model `{body['model_version']}`"
    return Check("/health", "pass", detail), body


def check_gate(url: str, transport: Transport) -> Check:
    response = transport("POST", f"{url}/api/predict", json_body={"record_ref": EXAMPLE_REF})
    if response.status == 401:
        return Check("access gate", "pass", "POST /api/predict without a token → 401")
    return Check(
        "access gate", "fail", f"POST /api/predict without a token → HTTP {response.status}"
    )


def check_predict(url: str, token: str, transport: Transport, model_version: Any) -> Check:
    response = transport(
        "POST",
        f"{url}/api/predict",
        headers={"Authorization": f"Bearer {token}"},
        json_body={"record_ref": EXAMPLE_REF},
    )
    body = response.body if isinstance(response.body, dict) else {}
    if response.status != 200:
        return Check("prediction", "fail", f"HTTP {response.status} {describe(response.body)}")
    problems = []
    predicted = body.get("predicted_class")
    score = body.get("malware_score")
    if predicted not in {"malware", "goodware"}:
        problems.append(f"predicted_class {predicted!r}")
    if not isinstance(score, int | float) or not 0.0 <= float(score) <= 1.0:
        problems.append(f"malware_score {score!r}")
    if body.get("model_version") != model_version:
        problems.append(f"model_version {body.get('model_version')!r} != /health's")
    if problems:
        return Check("prediction", "fail", "; ".join(problems))
    return Check("prediction", "pass", f"`{EXAMPLE_REF}` → {predicted} (score {score})")


def run(
    args: argparse.Namespace,
    token: str | None,
    *,
    transport: Transport = http_request,
    clock: Clock | None = None,
) -> list[Check]:
    clock = clock or Clock()
    checks: list[Check] = []
    try:
        response = get_health(args.url, transport, clock, args.wait, args.interval)
    except TransportError as exc:
        return [Check("/health", "fail", str(exc))]
    health, body = check_health(response, args.expect_commit)
    checks.append(health)
    try:
        checks.append(check_gate(args.url, transport))
        if args.skip_predict:
            checks.append(Check("prediction", "skip", "--skip-predict"))
        elif not token:
            status = "fail" if args.require_predict else "skip"
            checks.append(Check("prediction", status, "APP_ACCESS_TOKEN is not set"))
        else:
            checks.append(check_predict(args.url, token, transport, body.get("model_version")))
    except TransportError as exc:
        checks.append(Check("request", "fail", str(exc)))
    return checks


def markdown(title: str, url: str, checks: list[Check]) -> str:
    ok = all(c.status != "fail" for c in checks)
    icon = {"pass": "✅ pass", "fail": "❌ fail", "skip": "⏭️ skip"}
    lines = [
        f"### {title}: {'passed' if ok else 'FAILED'}",
        "",
        f"Target: `{url}`",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
        *(f"| {c.name} | {icon[c.status]} | {c.detail} |" for c in checks),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None, env: dict[str, str] | None = None) -> int:
    env = dict(os.environ) if env is None else env
    args = parse_args(argv, env)
    checks = run(args, env.get("APP_ACCESS_TOKEN") or None)
    for c in checks:
        print(f"[{c.status.upper():4}] {c.name}: {c.detail}", flush=True)
    if env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(markdown(args.title, args.url, checks))
    failed = [c.name for c in checks if c.status == "fail"]
    if failed:
        print(f"Smoke test FAILED: {', '.join(failed)}", flush=True)
        return EXIT_FAILED
    print("Smoke test passed", flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
