"""scripts/{deploy_render,smoke_deployed,provision_render}.py with a stubbed HTTP layer.

No network: every request goes to ``StubTransport``, which answers from a script of
responses per (method, path) and records what was sent. Polling loops run on a fake clock.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import deploy_render  # noqa: E402
import provision_render  # noqa: E402
import render_api  # noqa: E402
import smoke_deployed  # noqa: E402
from render_api import Response, TransportError  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "f" * 40
URL = "https://goodware-agent.onrender.com"
API = render_api.API_BASE
SERVICE = "srv-test"
SECRET_VALUES = ("rnd_secret_api_key", "sk-ant-secret", "access-secret", "admin-secret")


class FakeClock(render_api.Clock):
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class StubTransport:
    """Answers ``(method, url-without-query)`` from queued responses; the last one repeats."""

    def __init__(self, routes: dict[tuple[str, str], list[Response | Exception]]):
        self.routes = {k: list(v) for k, v in routes.items()}
        self.calls: list[dict] = []

    def __call__(self, method, url, *, headers=None, json_body=None, timeout=30.0):
        self.calls.append({"method": method, "url": url, "headers": headers, "json": json_body})
        key = (method, url.split("?", 1)[0])
        if key not in self.routes:
            raise AssertionError(f"unexpected request {key}")
        queue = self.routes[key]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    def sent(self, method: str, suffix: str) -> list[dict]:
        return [c for c in self.calls if c["method"] == method and c["url"].endswith(suffix)]


def deploy(status: str, commit: str = SHA, deploy_id: str = "dep-1") -> Response:
    return Response(200, {"id": deploy_id, "status": status, "commit": {"id": commit}})


def health(commit: str = SHA, status: str = "ok", model: str = "goodware-lgbm-1") -> Response:
    return Response(200, {"status": status, "git_commit": commit, "model_version": model})


# --- render_api ---------------------------------------------------------------------------


def test_auto_deploy_off_reads_both_fields():
    assert render_api.auto_deploy_off({"autoDeployTrigger": "off", "autoDeploy": "no"})
    assert render_api.auto_deploy_off({"autoDeploy": "no"})
    assert not render_api.auto_deploy_off({"autoDeployTrigger": "commit", "autoDeploy": "no"})
    assert not render_api.auto_deploy_off({"autoDeployTrigger": "checksPass"})
    assert not render_api.auto_deploy_off({"autoDeploy": "yes"})


def test_describe_keeps_error_messages_short_and_on_one_line():
    assert render_api.describe({"message": "not found"}) == "not found"
    assert render_api.describe({"error": {"code": "x"}}) == "x"
    assert render_api.describe("a\n  b") == "a b"
    assert len(render_api.describe("z" * 1000)) == 300
    assert render_api.describe(None) == ""


def test_http_request_reports_unreachable_hosts_without_the_query_string():
    with pytest.raises(TransportError) as info:
        render_api.http_request("GET", "http://127.0.0.1:9/health?access=tok", timeout=2)
    assert "access=tok" not in str(info.value)


# --- deploy_render ------------------------------------------------------------------------

DEPLOYS = f"{API}/services/{SERVICE}/deploys"


def deploy_opts(**overrides) -> deploy_render.Options:
    return deploy_render.Options(
        **{"sha": SHA, "service_id": SERVICE, "url": URL, "interval": 5.0} | overrides
    )


def test_deploy_success_triggers_the_exact_commit_and_waits_for_health(capsys):
    stub = StubTransport(
        {
            ("POST", DEPLOYS): [Response(201, deploy("created").body)],
            ("GET", f"{DEPLOYS}/dep-1"): [
                deploy("build_in_progress"),
                deploy("update_in_progress"),
                deploy("live"),
            ],
            # the old version answers first, then the new one
            ("GET", f"{URL}/health"): [health(OTHER_SHA), health(SHA)],
        }
    )
    code = deploy_render.run(deploy_opts(), "rnd_secret_api_key", transport=stub, clock=FakeClock())
    assert code == deploy_render.EXIT_OK
    (post,) = stub.sent("POST", "/deploys")
    assert post["json"] == {"commitId": SHA, "clearCache": "do_not_clear"}
    assert post["headers"]["Authorization"] == "Bearer rnd_secret_api_key"
    out = capsys.readouterr().out
    assert "live" in out and f"/health reports commit {SHA}" in out
    assert "rnd_secret_api_key" not in out


def test_deploy_failure_is_reported_and_health_is_not_polled(capsys):
    stub = StubTransport(
        {
            ("POST", DEPLOYS): [Response(201, deploy("created").body)],
            ("GET", f"{DEPLOYS}/dep-1"): [deploy("build_in_progress"), deploy("build_failed")],
        }
    )
    code = deploy_render.run(deploy_opts(), "k", transport=stub, clock=FakeClock())
    assert code == deploy_render.EXIT_FAILED
    assert "build_failed" in capsys.readouterr().out
    assert not stub.sent("GET", "/health")


def test_deploy_timeout_gives_up_after_the_limit(capsys):
    stub = StubTransport(
        {
            ("POST", DEPLOYS): [Response(201, deploy("queued").body)],
            ("GET", f"{DEPLOYS}/dep-1"): [deploy("build_in_progress")],
        }
    )
    clock = FakeClock()
    code = deploy_render.run(deploy_opts(timeout=60), "k", transport=stub, clock=clock)
    assert code == deploy_render.EXIT_TIMEOUT
    assert 60 <= clock.t <= 65
    assert "Timed out" in capsys.readouterr().out


def test_deploy_of_a_different_commit_is_a_failure(capsys):
    stub = StubTransport({("POST", DEPLOYS): [Response(201, deploy("created", OTHER_SHA).body)]})
    code = deploy_render.run(deploy_opts(), "k", transport=stub, clock=FakeClock())
    assert code == deploy_render.EXIT_FAILED
    assert "not " + SHA in capsys.readouterr().out


def test_health_commit_mismatch_after_a_live_deploy_fails(capsys):
    stub = StubTransport(
        {
            ("POST", DEPLOYS): [Response(201, deploy("live").body)],
            ("GET", f"{URL}/health"): [health(OTHER_SHA)],
        }
    )
    opts = deploy_opts(health_timeout=30)
    code = deploy_render.run(opts, "k", transport=stub, clock=FakeClock())
    assert code == deploy_render.EXIT_HEALTH
    assert f"last seen: {OTHER_SHA}" in capsys.readouterr().out


def test_health_unreachable_until_timeout_fails():
    stub = StubTransport(
        {
            ("POST", DEPLOYS): [Response(201, deploy("live").body)],
            ("GET", f"{URL}/health"): [TransportError("GET /health failed: refused")],
        }
    )
    opts = deploy_opts(health_timeout=20)
    assert deploy_render.run(opts, "k", transport=stub, clock=FakeClock()) == 4


def test_queued_deploy_without_a_body_is_found_by_commit():
    stub = StubTransport(
        {
            ("POST", DEPLOYS): [Response(202, None)],
            ("GET", DEPLOYS): [
                Response(200, []),
                Response(200, [{"deploy": deploy("queued").body, "cursor": "c"}]),
            ],
            ("GET", f"{DEPLOYS}/dep-1"): [deploy("live")],
            ("GET", f"{URL}/health"): [health()],
        }
    )
    assert deploy_render.run(deploy_opts(), "k", transport=stub, clock=FakeClock()) == 0


def test_render_api_error_exits_with_the_config_code(capsys):
    stub = StubTransport({("POST", DEPLOYS): [Response(401, {"message": "unauthorized"})]})
    assert deploy_render.run(deploy_opts(), "k", transport=stub, clock=FakeClock()) == 2
    assert "HTTP 401 unauthorized" in capsys.readouterr().out


def test_deploy_main_requires_the_api_key_and_a_full_sha(tmp_path, capsys):
    env = {"RENDER_SERVICE_ID": SERVICE, "DEPLOY_URL": URL, "GITHUB_SHA": SHA}
    assert deploy_render.main([], env) == deploy_render.EXIT_CONFIG
    assert "RENDER_API_KEY is not set" in capsys.readouterr().out
    with pytest.raises(SystemExit) as info:
        deploy_render.main(["--sha", "abc123"], env | {"RENDER_API_KEY": "k"})
    assert info.value.code == 2


def test_deploy_main_writes_the_step_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(deploy_render, "run", lambda opts, key: deploy_render.EXIT_OK)
    env = {
        "RENDER_API_KEY": "k",
        "RENDER_SERVICE_ID": SERVICE,
        "DEPLOY_URL": URL + "/",
        "GITHUB_SHA": SHA,
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    assert deploy_render.main([], env) == 0
    assert SHA in summary.read_text() and "live" in summary.read_text()


# --- smoke_deployed -----------------------------------------------------------------------

PREDICT = f"{URL}/api/predict"


def smoke_args(*extra: str) -> object:
    return smoke_deployed.parse_args(["--url", URL, "--expect-commit", SHA, *extra], {})


def prediction(model: str = "goodware-lgbm-1", cls: str = "malware", score=0.97) -> Response:
    return Response(200, {"predicted_class": cls, "malware_score": score, "model_version": model})


class GateAwareStub(StubTransport):
    """/api/predict answers 401 without a Bearer header and ``authed`` with one."""

    def __init__(self, health_responses, authed: Response, unauthed: Response | None = None):
        super().__init__({("GET", f"{URL}/health"): health_responses})
        self.authed = authed
        self.unauthed = unauthed or Response(401, {"ok": False})

    def __call__(self, method, url, *, headers=None, json_body=None, timeout=30.0):
        if url == PREDICT:
            self.calls.append({"method": method, "url": url, "headers": headers, "json": json_body})
            return self.authed if (headers or {}).get("Authorization") else self.unauthed
        return super().__call__(method, url, headers=headers, json_body=json_body)


def statuses(checks) -> dict[str, str]:
    return {c.name: c.status for c in checks}


def test_smoke_success_with_token():
    stub = GateAwareStub([health()], prediction())
    checks = smoke_deployed.run(smoke_args(), "access-secret", transport=stub, clock=FakeClock())
    assert statuses(checks) == {"/health": "pass", "access gate": "pass", "prediction": "pass"}
    authed = [c for c in stub.calls if c["headers"]]
    assert authed[0]["json"] == {"record_ref": "example:malware_example"}


def test_smoke_detects_an_open_gate():
    stub = GateAwareStub([health()], prediction(), unauthed=prediction())
    checks = smoke_deployed.run(smoke_args(), "access-secret", transport=stub, clock=FakeClock())
    assert statuses(checks)["access gate"] == "fail"


def test_smoke_commit_mismatch_fails_health():
    stub = GateAwareStub([health(OTHER_SHA)], prediction())
    checks = smoke_deployed.run(smoke_args(), None, transport=stub, clock=FakeClock())
    assert checks[0].status == "fail" and "expected" in checks[0].detail


def test_smoke_bad_health_body_lists_every_problem():
    stub = GateAwareStub([Response(503, {"status": "down"})], prediction())
    (check, *_) = smoke_deployed.run(smoke_args(), None, transport=stub, clock=FakeClock())
    assert check.status == "fail"
    for part in ("HTTP 503", "status 'down'", "no model_version", "git_commit"):
        assert part in check.detail


def test_smoke_waits_for_the_app_to_come_up():
    clock = FakeClock()
    stub = GateAwareStub([TransportError("refused"), Response(502, None), health()], prediction())
    args = smoke_args("--wait", "60", "--skip-predict")
    checks = smoke_deployed.run(args, None, transport=stub, clock=clock)
    assert statuses(checks) == {"/health": "pass", "access gate": "pass", "prediction": "skip"}
    assert len(clock.sleeps) == 2


def test_smoke_unreachable_after_waiting_fails():
    stub = GateAwareStub([TransportError("refused")], prediction())
    checks = smoke_deployed.run(smoke_args("--wait", "9"), None, transport=stub, clock=FakeClock())
    assert statuses(checks) == {"/health": "fail"}


@pytest.mark.parametrize(
    ("response", "problem"),
    [
        (Response(422, {"error": {"message": "unknown example"}}), "HTTP 422 unknown example"),
        (prediction(cls="maybe"), "predicted_class"),
        (prediction(score=1.5), "malware_score"),
        (prediction(model="other"), "model_version"),
    ],
)
def test_smoke_rejects_a_bad_prediction(response, problem):
    stub = GateAwareStub([health()], response)
    checks = smoke_deployed.run(smoke_args(), "access-secret", transport=stub, clock=FakeClock())
    assert checks[-1].status == "fail" and problem in checks[-1].detail


def test_smoke_without_token_skips_or_fails_on_require():
    stub = GateAwareStub([health()], prediction())
    skipped = smoke_deployed.run(smoke_args(), None, transport=stub, clock=FakeClock())
    required = smoke_deployed.run(
        smoke_args("--require-predict"), None, transport=stub, clock=FakeClock()
    )
    assert skipped[-1].status == "skip" and required[-1].status == "fail"


def test_smoke_main_writes_summary_and_exit_code(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    stub = GateAwareStub([health()], prediction())
    real_run = smoke_deployed.run
    monkeypatch.setattr(
        smoke_deployed, "run", lambda args, token: real_run(args, token, transport=stub)
    )
    env = {"APP_ACCESS_TOKEN": "access-secret", "GITHUB_STEP_SUMMARY": str(summary)}
    assert smoke_deployed.main(["--url", URL, "--expect-commit", SHA], env) == 0
    text = summary.read_text()
    assert "Smoke test: passed" in text and "| prediction | ✅ pass |" in text
    assert "access-secret" not in text + capsys.readouterr().out

    stub.routes[("GET", f"{URL}/health")] = [health(OTHER_SHA)]
    assert smoke_deployed.main(["--url", URL, "--expect-commit", SHA], env) == 1
    assert "FAILED" in summary.read_text()


def test_smoke_requires_a_url():
    with pytest.raises(SystemExit):
        smoke_deployed.parse_args([], {})


# --- provision_render ---------------------------------------------------------------------

SERVICES = f"{API}/services"


def service(auto="off", url=URL) -> dict:
    return {
        "id": SERVICE,
        "name": "goodware-agent",
        "autoDeploy": "no" if auto == "off" else "yes",
        "autoDeployTrigger": auto,
        "dashboardUrl": f"https://dashboard.render.com/web/{SERVICE}",
        "serviceDetails": {"url": url, "healthCheckPath": "/health"},
    }


def provision_env(**extra) -> dict[str, str]:
    return {
        "RENDER_API_KEY": "rnd_secret_api_key",
        "RENDER_OWNER_ID": "tea-owner",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        **extra,
    }


def provision_routes(existing: list, read_back: dict) -> dict:
    return {
        ("GET", SERVICES): [Response(200, existing)],
        ("POST", SERVICES): [Response(201, {"service": service(), "deployId": "dep-0"})],
        ("PATCH", f"{SERVICES}/{SERVICE}"): [Response(200, read_back)],
        ("GET", f"{SERVICES}/{SERVICE}"): [Response(200, read_back)],
    }


def test_provision_creates_the_service_and_writes_generated_secrets(tmp_path, capsys):
    env_file = tmp_path / ".env.render"
    env_file.write_text("OTHER=1\nSECRET_KEY=old\n")
    stub = StubTransport(provision_routes([], service()))
    args = provision_render.parse_args(["--write-env", str(env_file)])
    assert provision_render.provision(args, provision_env(), transport=stub) == 0

    (create,) = stub.sent("POST", "/services")
    body = create["json"]
    assert body["type"] == "web_service" and body["name"] == "goodware-agent"
    assert body["ownerId"] == "tea-owner" and body["branch"] == "main"
    assert body["repo"] == "https://github.com/seantmalone/quantic-goodware"
    assert body["autoDeployTrigger"] == "off" and "autoDeploy" not in body
    details = body["serviceDetails"]
    assert details["runtime"] == "docker" and details["plan"] == "free"
    assert details["region"] == "oregon" and details["healthCheckPath"] == "/health"
    env_vars = {v["key"]: v["value"] for v in body["envVars"]}
    assert env_vars["ANTHROPIC_API_KEY"] == "sk-ant-secret"
    assert env_vars["LLM_MODEL"] == "claude-sonnet-5-5" and env_vars["TRUST_PROXY_HOPS"] == "1"
    assert all(env_vars[k] for k in ("APP_ACCESS_TOKEN", "SECRET_KEY", "ADMIN_TOKEN"))
    (patch,) = stub.sent("PATCH", f"/{SERVICE}")
    assert patch["json"]["autoDeployTrigger"] == "off"

    written = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert written["OTHER"] == "1"
    for key in ("APP_ACCESS_TOKEN", "SECRET_KEY", "ADMIN_TOKEN"):
        assert written[key] == env_vars[key]
    assert stat.S_IMODE(os.stat(env_file).st_mode) == 0o600

    out = capsys.readouterr().out
    assert f"RENDER_SERVICE_ID={SERVICE}" in out and f"DEPLOY_URL={URL}" in out
    for secret in (*SECRET_VALUES, *(env_vars[k] for k in provision_render.GENERATED)):
        assert secret not in out


def test_provision_refuses_to_generate_secrets_without_write_env():
    stub = StubTransport(provision_routes([], service()))
    args = provision_render.parse_args([])
    with pytest.raises(provision_render.ConfigError, match="--write-env"):
        provision_render.provision(args, provision_env(), transport=stub)
    assert not stub.sent("POST", "/services")


def test_provision_updates_an_existing_service_without_rotating_tokens(capsys):
    existing = [{"service": service(), "cursor": "c"}]
    routes = provision_routes(existing, service())
    for key in ("ANTHROPIC_API_KEY", *provision_render.PLAIN_DEFAULTS, "KEEP_ALIVE_URL"):
        routes[("PUT", f"{SERVICES}/{SERVICE}/env-vars/{key}")] = [Response(200, {})]
    stub = StubTransport(routes)
    args = provision_render.parse_args(["--keep-alive"])
    env = provision_env(LLM_EFFORT="low")
    assert provision_render.provision(args, env, transport=stub) == 0
    assert not stub.sent("POST", "/services")
    puts = {
        c["url"].rsplit("/", 1)[1]: c["json"]["value"] for c in stub.calls if c["method"] == "PUT"
    }
    assert puts["LLM_EFFORT"] == "low"
    assert puts["KEEP_ALIVE_URL"] == f"{URL}/health"
    assert not set(puts) & set(provision_render.GENERATED)
    assert "Left unchanged" in capsys.readouterr().out


def test_provision_fails_when_auto_deploy_is_still_on():
    existing = [{"service": service(), "cursor": "c"}]
    routes = provision_routes(existing, service(auto="commit"))
    for key in ("ANTHROPIC_API_KEY", *provision_render.PLAIN_DEFAULTS):
        routes[("PUT", f"{SERVICES}/{SERVICE}/env-vars/{key}")] = [Response(200, {})]
    stub = StubTransport(routes)
    args = provision_render.parse_args([])
    assert provision_render.provision(args, provision_env(), transport=stub) == 1


def test_provision_main_reports_configuration_and_api_errors(monkeypatch, capsys):
    assert provision_render.main([], {"RENDER_API_KEY": "k"}) == 2
    assert "RENDER_OWNER_ID" in capsys.readouterr().out
    assert provision_render.main([], provision_env(ANTHROPIC_API_KEY="")) == 2

    def refuse(*_, **__):
        return Response(403, {"message": "repository not accessible"})

    real = provision_render.provision
    monkeypatch.setattr(
        provision_render, "provision", lambda args, env: real(args, env, transport=refuse)
    )
    assert provision_render.main([], provision_env()) == 2
    out = capsys.readouterr().out
    assert "HTTP 403 repository not accessible" in out
    assert "rnd_secret_api_key" not in out
