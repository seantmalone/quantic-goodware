"""Direct model route, uploads, pasted records, bundled samples, limits and session isolation."""

import io
import json

import pandas as pd

from conftest import ADMIN_TOKEN, session_id_of, upload
from goodware.data.schema import INPUT_COLUMNS
from goodware.tools.fakes import csv_bytes, make_record, make_rows
from goodware.web.ratelimit import RateLimiter

# --- /api/predict ------------------------------------------------------------------------


def test_predict_valid_inline_record(world):
    client = world.client()
    response = client.post("/api/predict", json={"record": make_record(Entropy=1.6)})
    assert response.status_code == 200
    body = response.json
    assert body["ok"] is True
    assert body["predicted_class"] == "goodware"
    assert body["malware_score"] == 0.2
    assert body["threshold"] == 0.5
    assert body["model_version"] == "fake-1"
    assert body["result_id"].startswith("r_")
    stored = world.store.load_result(session_id_of(client), body["result_id"])
    assert stored["summary"]["predicted_class"] == "goodware"


def test_predict_accepts_a_bare_record_and_an_example_ref(world):
    client = world.client()
    bare = client.post("/api/predict", json=make_record(Entropy=7.2))
    assert bare.status_code == 200 and bare.json["predicted_class"] == "malware"
    ref = client.post("/api/predict", json={"record_ref": "example:goodware_example"})
    assert ref.status_code == 200 and ref.json["predicted_class"] == "goodware"


def test_predict_malformed_features(world):
    client = world.client()
    record = make_record(Entropy="high", Size=12.5)
    response = client.post("/api/predict", json={"record": record})
    assert response.status_code == 422
    error = response.json["error"]
    assert response.json["ok"] is False
    assert error["code"] == "invalid_record"
    assert "Entropy must be a number" in error["message"]
    assert "Size must be an integer" in error["message"]
    assert "predicted_class" not in response.json
    assert world.model.calls == []


def test_predict_missing_features_and_label(world):
    client = world.client()
    record = make_record()
    del record["Entropy"], record["Machine"]
    record["Label"] = 1
    response = client.post("/api/predict", json={"record": record})
    assert response.status_code == 422
    message = response.json["error"]["message"]
    assert "missing feature(s): ['Entropy', 'Machine']" in message
    assert "Label is the true class" in message


def test_predict_rejects_non_object_body(world):
    client = world.client()
    assert client.post("/api/predict", json=[1, 2]).status_code == 400
    assert client.post("/api/predict", data="nope").status_code == 400


# --- uploads -----------------------------------------------------------------------------


def test_upload_valid_csv(world):
    client = world.client()
    response = upload(client, "my data.csv", csv_bytes(make_rows([0, 1, 1])))
    assert response.status_code == 200
    body = response.json
    assert body["rows"] == 3 and body["has_label"] is True
    assert body["filename"] == "my data.csv"
    assert body["file_id"].startswith("f_")


def test_upload_rejections(make_world):
    world = make_world(UPLOAD_MAX_ROWS="5", UPLOAD_MAX_BYTES="20000")
    client = world.client()
    good = csv_bytes(make_rows([0, 1]))

    wrong_type = upload(client, "data.xlsx", good)
    assert wrong_type.status_code == 415
    assert wrong_type.json["error"]["code"] == "unsupported_type"

    too_many = upload(client, "rows.csv", csv_bytes(make_rows([0, 1] * 3)))
    assert too_many.status_code == 413
    assert too_many.json["error"]["code"] == "too_many_rows"

    big = csv_bytes(make_rows([0])).replace(b"user32.dll", b"user32.dll " + b"x" * 30000)
    oversize = upload(client, "big.csv", big)
    assert oversize.status_code == 413
    assert oversize.json["error"]["code"] == "file_too_large"

    huge = upload(client, "huge.csv", b"a," * 200_000)  # above MAX_CONTENT_LENGTH
    assert huge.status_code == 413
    assert huge.json["error"]["code"] == "file_too_large"

    frame = pd.read_csv(io.BytesIO(good), dtype=str, keep_default_na=False)
    missing = upload(
        client, "missing.csv", frame.drop(columns=["Entropy"]).to_csv(index=False).encode()
    )
    assert missing.status_code == 422
    assert missing.json["error"]["code"] == "missing_columns"
    assert "Entropy" in missing.json["error"]["message"]

    binary = upload(client, "bin.csv", b"\x00\x01\x02 binary")
    assert binary.status_code == 415
    assert binary.json["error"]["code"] == "not_csv"

    assert client.post("/api/upload", data={}).json["error"]["code"] == "no_file"
    assert world.store.list_uploads(session_id_of(client)) == []


# --- pasted records ------------------------------------------------------------------------


def test_record_round_trip(world):
    client = world.client()
    record = make_record(Entropy=7.2, ImportedSymbols='LoadLibraryA, "quoted"\nnext line')
    response = client.post("/api/record", json={"record": record})
    assert response.status_code == 200
    body = response.json
    assert body["rows"] == 1 and body["has_label"] is False
    assert body["record_ref"] == f"file:{body['file_id']}#1"
    sid = session_id_of(client)
    stored = pd.read_csv(
        io.BytesIO(world.store.read_upload(sid, body["file_id"])),
        dtype=str,
        keep_default_na=False,
    )
    assert list(stored.columns) == list(INPUT_COLUMNS)
    assert stored.loc[0, "ImportedSymbols"] == record["ImportedSymbols"]
    predicted = client.post("/api/predict", json={"record_ref": body["record_ref"]})
    assert predicted.status_code == 200
    assert predicted.json["predicted_class"] == "malware"
    assert predicted.json["source"] == f"file {body['file_id']}, row 1"


def test_record_validation_errors(world):
    client = world.client()
    record = make_record()
    del record["Size"]
    response = client.post("/api/record", json=record)
    assert response.status_code == 422
    error = response.json["error"]
    assert error["code"] == "invalid_record"
    assert error["missing"] == ["Size"]
    assert client.post("/api/record", json=["x"]).status_code == 400


# --- bundled samples ------------------------------------------------------------------------


def test_sample_copy_into_session(world):
    client = world.client()
    response = client.post("/api/samples/labeled_eval.csv")
    assert response.status_code == 200
    body = response.json
    assert body["rows"] == 20 and body["has_label"] is True
    assert body["sample"] == "labeled_eval.csv"
    infos = world.store.list_uploads(session_id_of(client))
    assert [i.file_id for i in infos] == [body["file_id"]]


def test_sample_download_and_unknown_names(world):
    client = world.client()
    with client.get("/samples/batch_unlabeled.csv") as response:
        assert response.status_code == 200
        assert response.headers["Content-Type"].startswith("text/csv")
        assert "attachment" in response.headers["Content-Disposition"]
        assert response.data == (world.samples / "batch_unlabeled.csv").read_bytes()
    with client.get("/samples/malware_example.json") as response:
        assert json.loads(response.data)["Entropy"] == 7.2
    for name in ("nope.csv", "..%2Fdata.csv", "README.md", "labeled_eval.csv.bak"):
        assert client.get(f"/samples/{name}").status_code == 404
        assert client.post(f"/api/samples/{name}").status_code == 404


def test_chat_page_shows_only_presets_whose_files_exist(world):
    client = world.client()
    html = client.get("/").data.decode()
    assert "Classify the sample batch" in html
    assert "Evaluate a single-class file" in html
    (world.samples / "labeled_single_class.csv").unlink()
    (world.samples / "malware_example.json").unlink()
    html = client.get("/").data.decode()
    assert "Evaluate a single-class file" not in html
    assert "Classify the example malware record" not in html
    assert "Evaluate, then classify" not in html  # needs malware_example
    assert "Classify the example goodware record" in html


# --- limits -----------------------------------------------------------------------------------


def test_chat_message_limits(world):
    client = world.client()
    too_long = client.post("/api/chat", json={"message": "x" * 8001})
    assert too_long.status_code == 400
    assert too_long.json["error"]["code"] == "message_too_long"
    empty = client.post("/api/chat", json={"message": "   "})
    assert empty.json["error"]["code"] == "empty_message"
    bad = client.post("/api/chat", json={"message": "hi", "attachments": "f_1"})
    assert bad.json["error"]["code"] == "invalid_attachments"
    unknown = client.post("/api/chat", json={"message": "hi", "attachments": ["f_000000000000"]})
    assert unknown.status_code == 400
    assert unknown.json["error"]["code"] == "unknown_file"
    assert world.chat.calls == []


def test_rate_limit_returns_429(make_world):
    world = make_world(RATE_UPLOAD_PER_MIN="2")
    client = world.client()
    for _ in range(2):
        assert client.post("/api/samples/batch_unlabeled.csv").status_code == 200
    limited = client.post("/api/samples/batch_unlabeled.csv")
    assert limited.status_code == 429
    assert limited.json["error"]["code"] == "rate_limited"
    assert "wait" in limited.json["error"]["message"]
    assert int(limited.headers["Retry-After"]) >= 1
    # Another session is limited separately.
    assert world.client().post("/api/samples/batch_unlabeled.csv").status_code == 200


def test_chat_rate_limit(make_world):
    from goodware.agent.chat_model import text_reply

    world = make_world(RATE_CHAT_PER_MIN="1")
    world.chat.add(text_reply("Which file do you mean?"))
    client = world.client()
    assert client.post("/api/chat", json={"message": "classify it"}).status_code == 200
    second = client.post("/api/chat", json={"message": "again"})
    assert second.status_code == 429
    assert len(world.chat.calls) == 1


def test_rate_limiter_window():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    checks = [("chat", "s1", 2), ("chat_ip", "ip", 3)]
    assert limiter.hit(checks) is None
    assert limiter.hit(checks) is None
    wait = limiter.hit(checks)
    assert wait is not None and 0 < wait <= 60
    assert limiter.hit([("chat", "s2", 2), ("chat_ip", "ip", 3)]) is None
    assert limiter.hit([("chat", "s3", 2), ("chat_ip", "ip", 3)]) is not None  # IP limit
    now[0] = 61.0
    assert limiter.hit(checks) is None
    assert limiter.hit([("x", "y", 0)]) is None  # 0 disables a check


# --- sessions ---------------------------------------------------------------------------------


def test_sessions_are_isolated(world):
    alice, bob = world.client(), world.client()
    file_id = alice.post("/api/samples/labeled_eval.csv").json["file_id"]
    result_id = alice.post("/api/predict", json={"record_ref": "example:malware_example"}).json[
        "result_id"
    ]
    bob.get("/")
    assert session_id_of(alice) != session_id_of(bob)
    assert alice.get(f"/results/{result_id}").status_code == 200
    assert bob.get(f"/results/{result_id}").status_code == 404
    assert bob.get(f"/results/{result_id}.csv").status_code == 404
    stolen = bob.post("/api/predict", json={"record_ref": f"file:{file_id}#1"})
    assert stolen.status_code == 422
    assert stolen.json["error"]["code"] == "unknown_file"
    chat = bob.post("/api/chat", json={"message": "use it", "attachments": [file_id]})
    assert chat.status_code == 400 and chat.json["error"]["code"] == "unknown_file"
    assert file_id not in bob.get("/").data.decode()
    assert world.chat.calls == []


def test_tampered_session_cookie_gets_a_new_session(world):
    client = world.client()
    client.get("/")
    first = session_id_of(client)
    client.set_cookie("gw_session", "forged-value")
    client.get("/")
    assert session_id_of(client) != first


def test_new_session_clears_data(world):
    client = world.client()
    file_id = client.post("/api/samples/labeled_eval.csv").json["file_id"]
    old = session_id_of(client)
    assert client.post("/api/session/new").json["ok"] is True
    assert session_id_of(client) != old
    assert not (world.store.sessions_dir / old).exists()
    assert file_id not in client.get("/").data.decode()


def test_fault_route_requires_admin_token(world):
    client = world.client()
    assert client.post("/api/admin/fault").status_code == 404
    assert client.post("/api/admin/fault", headers={"X-Admin-Token": "wrong"}).status_code == 404
    ok = client.post("/api/admin/fault", headers={"X-Admin-Token": ADMIN_TOKEN})
    assert ok.status_code == 200 and ok.json["armed"] is True
    assert world.store.fail_next_tool_armed(session_id_of(client))
    failed = client.post("/api/predict", json={"record_ref": "example:malware_example"})
    assert failed.status_code == 500
    assert failed.json["ok"] is False and failed.json["error"]["code"] == "tool_failure"
    assert "predicted_class" not in failed.json
    again = client.post("/api/predict", json={"record_ref": "example:malware_example"})
    assert again.status_code == 200  # the fault is one-shot


def test_fault_route_is_404_when_admin_token_unset(make_world):
    world = make_world(ADMIN_TOKEN=None)
    client = world.client()
    assert client.post("/api/admin/fault", headers={"X-Admin-Token": ""}).status_code == 404


def test_unknown_routes_are_404_json_or_html(world):
    client = world.client()
    api = client.get("/api/nothing")
    assert api.status_code == 404 and api.json["error"]["code"] == "not_found"
    page = client.get("/nothing", headers={"Accept": "text/html"})
    assert page.status_code == 404 and b"Not found" in page.data
    assert client.get("/results/not-an-id").status_code == 404
