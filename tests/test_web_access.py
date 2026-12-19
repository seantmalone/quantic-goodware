"""Access gate, production start-up checks, /health and security headers."""

import sys
import types

import pytest

from conftest import ACCESS_TOKEN
from goodware.tools.fakes import FakeModel
from goodware.web import ConfigurationError, create_app
from goodware.web.access import COOKIE_NAME, safe_next
from goodware.web.settings import settings_from_env


def test_html_request_without_token_gets_access_page(world):
    client = world.client(authed=False)
    response = client.get("/")
    assert response.status_code == 401
    assert b"Access key required" in response.data
    assert b'name="token"' in response.data


def test_api_request_without_token_gets_json_401(world):
    client = world.client(authed=False)
    response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 401
    assert response.json["error"]["code"] == "access_required"
    assert response.headers["WWW-Authenticate"].startswith("Bearer")
    assert world.chat.calls == []


def test_query_token_sets_cookie_and_strips_parameter(world):
    client = world.client(authed=False)
    response = client.get(f"/results/r_000000000000?show=FN&access={ACCESS_TOKEN}")
    assert response.status_code == 303
    assert response.headers["Location"] == "/results/r_000000000000?show=FN"
    cookie = response.headers["Set-Cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=")
    assert ACCESS_TOKEN not in cookie  # an HMAC, never the token itself
    assert "HttpOnly" in cookie
    assert "SameSite=Lax" in cookie
    assert "Secure" not in cookie  # testing mode
    assert client.get("/").status_code == 200


def test_wrong_query_token_is_rejected_without_cookie(world):
    client = world.client(authed=False)
    response = client.get("/?access=nope")
    assert response.status_code == 401
    assert "Set-Cookie" not in response.headers or COOKIE_NAME not in response.headers.get(
        "Set-Cookie", ""
    )
    assert b"not valid" in response.data
    assert client.get("/").status_code == 401


def test_bearer_header(world):
    client = world.client(authed=False)
    ok = client.post(
        "/api/predict",
        json={"record_ref": "example:malware_example"},
        headers={"Authorization": f"Bearer {ACCESS_TOKEN}"},
    )
    assert ok.status_code == 200
    assert ok.json["predicted_class"] == "malware"
    bad = client.post(
        "/api/predict",
        json={"record_ref": "example:malware_example"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert bad.status_code == 401


def test_access_form_post(world):
    client = world.client(authed=False)
    bad = client.post("/access", data={"token": "wrong", "next": "/"})
    assert bad.status_code == 401
    good = client.post("/access", data={"token": ACCESS_TOKEN, "next": "//evil.example/x"})
    assert good.status_code == 303
    assert good.headers["Location"] == "/"  # no open redirect
    assert client.get("/").status_code == 200


def test_safe_next():
    assert safe_next("/results/r_1?x=1") == "/results/r_1?x=1"
    for bad in (None, "", "https://evil.example", "//evil.example", "/\\evil", "javascript:x"):
        assert safe_next(bad) == "/"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"GIT_SHA": "abc1234", "RENDER_GIT_COMMIT": "def5678"}, "abc1234"),
        ({"GIT_SHA": " ", "RENDER_GIT_COMMIT": "def5678"}, "def5678"),
        ({"RENDER_GIT_COMMIT": "def5678"}, "def5678"),
        ({}, "dev"),
    ],
)
def test_git_commit_prefers_git_sha_then_render_commit_then_dev(env, expected):
    assert settings_from_env(env).git_sha == expected


def test_health_is_open_and_has_the_expected_shape(make_world):
    world = make_world(GIT_SHA="abc1234")
    client = world.client(authed=False)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json
    assert body["status"] == "ok"
    assert body["model_version"] == "fake-1"
    assert body["model_name"] == "fake-entropy"
    assert body["git_commit"] == "abc1234"
    assert body["llm_configured"] is True
    assert "started_at" in body
    assert world.chat.calls == []  # never calls the AI model
    assert "Set-Cookie" not in response.headers  # no session for an open probe


def test_static_files_are_open(world):
    client = world.client(authed=False)
    for path in ("/static/app.css", "/static/chat.js"):
        with client.get(path) as response:
            assert response.status_code == 200


def test_security_headers(world):
    client = world.client()
    response = client.get("/")
    csp = response.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "unsafe-inline" not in csp
    assert "frame-ancestors 'none'" in csp
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Cache-Control"] == "no-store"
    # The page has no inline executable script: only JSON data blocks and external files.
    html = response.data.decode()
    assert "<script>" not in html
    assert html.count("<script") == html.count('type="application/json"') + html.count(" src=")


def test_production_requires_token_and_secret(tmp_path):
    base = {"DATA_DIR": str(tmp_path)}
    with pytest.raises(ConfigurationError, match="APP_ACCESS_TOKEN"):
        create_app(env=base | {"SECRET_KEY": "s"}, model=FakeModel(), background=False)
    with pytest.raises(ConfigurationError, match="SECRET_KEY"):
        create_app(env=base | {"APP_ACCESS_TOKEN": "t"}, model=FakeModel(), background=False)


def test_production_mode_cookies_are_secure(tmp_path):
    env = {"DATA_DIR": str(tmp_path), "APP_ACCESS_TOKEN": "t", "SECRET_KEY": "s"}
    app = create_app(env=env, model=FakeModel(), background=False)
    client = app.test_client()
    response = client.get("/?access=t")
    assert "Secure" in response.headers["Set-Cookie"]
    assert "Strict-Transport-Security" in response.headers
    page = client.get("/")
    assert page.status_code == 200
    assert "Secure" in page.headers["Set-Cookie"]  # the session cookie too
    # No API key configured: chat reports it clearly instead of failing obscurely.
    assert b"not configured" in page.data
    assert client.get("/health").json["llm_configured"] is False
    assert client.get("/health").json["llm_model"] is None


def test_unconfigured_chat_model_reports_a_clear_error(tmp_path):
    env = {"DATA_DIR": str(tmp_path), "APP_ACCESS_TOKEN": "t", "SECRET_KEY": "s"}
    app = create_app(env=env, model=FakeModel(), background=False)
    client = app.test_client()
    client.get("/?access=t")
    turn = client.post("/api/chat", json={"message": "hello"}).json
    assert turn["status"] == "model_error"
    assert any("not configured" in n for n in turn["notices"])


def _stub_loader(monkeypatch, load_production):
    ml = types.ModuleType("goodware.ml")
    artifact = types.ModuleType("goodware.ml.artifact")
    artifact.load_production = load_production  # type: ignore[attr-defined]
    ml.artifact = artifact  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "goodware.ml", ml)
    monkeypatch.setitem(sys.modules, "goodware.ml.artifact", artifact)


def test_default_model_comes_from_load_production(tmp_path, monkeypatch):
    _stub_loader(monkeypatch, lambda: FakeModel(threshold=0.4))
    app = create_app(env={"DATA_DIR": str(tmp_path), "FLASK_DEBUG": "1"}, background=False)
    assert app.test_client().get("/health").json["threshold"] == 0.4


def test_model_that_cannot_load_fails_startup(tmp_path, monkeypatch):
    def broken():
        raise FileNotFoundError("models/production.joblib")

    _stub_loader(monkeypatch, broken)
    env = {"DATA_DIR": str(tmp_path), "FLASK_DEBUG": "1"}
    with pytest.raises(ConfigurationError, match="could not be loaded"):
        create_app(env=env, background=False)


def test_debug_without_token_disables_gate(tmp_path):
    env = {"DATA_DIR": str(tmp_path), "FLASK_DEBUG": "1"}
    app = create_app(env=env, model=FakeModel(), background=False)
    assert app.test_client().get("/").status_code == 200


def test_blank_web_settings_mean_unset():
    env = {"RATE_CHAT_PER_MIN": "", "SESSION_TTL_SECONDS": " ", "ADMIN_TOKEN": "", "GIT_SHA": ""}
    s = settings_from_env(env)
    assert (s.rate_chat_per_min, s.session_ttl_seconds) == (10, 6 * 3600)
    assert s.admin_token is None and s.git_sha == "dev"
