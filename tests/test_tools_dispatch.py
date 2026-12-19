import json

import pytest

from goodware.data.schema import INPUT_COLUMNS
from goodware.tools import TOOL_SPECS, ToolDispatcher, tool_definitions
from goodware.tools.fakes import FakeModel, csv_bytes, make_record, make_rows
from goodware.tools.registry import schema_errors
from goodware.tools.store import SessionStore, new_session_id


@pytest.fixture
def setup(tmp_path):
    store = SessionStore(tmp_path)
    sid = new_session_id()
    fid = store.save_upload(sid, "l.csv", csv_bytes(make_rows([1, 0, 1]))).file_id
    return ToolDispatcher(FakeModel(), store), store, sid, fid


def test_tool_definitions_shape():
    defs = tool_definitions()
    assert [d["name"] for d in defs] == [
        "predict_record", "predict_batch", "evaluate_labeled", "get_result"
    ]  # fmt: skip
    for d in defs:
        assert set(d) <= {"name", "description", "input_schema", "strict"}
        assert d["input_schema"]["type"] == "object"
        assert d["input_schema"]["additionalProperties"] is False
        json.dumps(d)
    strict = {d["name"] for d in defs if d.get("strict")}
    assert strict == {"predict_batch", "evaluate_labeled", "get_result"}

    # strict schemas avoid unsupported numeric/string constraints
    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for v in node:
                yield from keys(v)

    used = set(keys([d["input_schema"] for d in defs if d.get("strict")]))
    for keyword in ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"):
        assert keyword not in used
    # every feature name is in the predict_record description
    assert all(c in defs[0]["description"] for c in INPUT_COLUMNS)


def test_success_result_shape(setup):
    d, store, sid, fid = setup
    out = d.dispatch(sid, "predict_batch", {"file_id": fid})
    assert out.ok and out.error is None and out.result["ok"] is True
    assert out.result_id == out.result["result_id"]
    assert out.duration_ms >= 0


@pytest.mark.parametrize(
    ("name", "raw", "code"),
    [
        ("predict_batch", {}, "invalid_arguments"),
        ("predict_batch", {"file_id": 5}, "invalid_arguments"),
        ("predict_batch", {"file_id": "f_x", "extra": 1}, "invalid_arguments"),
        ("predict_batch", "{not json", "invalid_arguments"),
        ("predict_batch", ["file_id"], "invalid_arguments"),
        ("evaluate_labeled", {"file_id": "x", "min_accuracy": "98%"}, "invalid_arguments"),
        ("get_result", {"result_id": "r_x", "outcome": "fn"}, "invalid_arguments"),
        ("get_result", {"result_id": "r_x", "limit": True}, "invalid_arguments"),
        ("get_result", {"result_id": "r_x", "row_numbers": [1, "2"]}, "invalid_arguments"),
        ("predict_record", {"record": "a,b,c"}, "invalid_arguments"),
        ("delete_everything", {}, "unknown_tool"),
        ("predict_batch", {"file_id": "f_000000000000"}, "unknown_file"),
        ("get_result", {"result_id": "r_000000000000"}, "unknown_result"),
    ],
)
def test_bad_calls_become_structured_errors(setup, name, raw, code):
    d, store, sid, fid = setup
    out = d.dispatch(sid, name, raw)
    assert not out.ok and out.result_id is None
    assert out.result == {"ok": False, "error": out.error}
    assert out.error["code"] == code and out.error["message"]


def test_json_string_input_is_parsed(setup):
    d, store, sid, fid = setup
    assert d.dispatch(sid, "predict_batch", json.dumps({"file_id": fid})).ok


def test_model_exception_is_contained(setup, caplog):
    _, store, sid, fid = setup
    d = ToolDispatcher(FakeModel(fail=True), store)
    out = d.dispatch(sid, "predict_batch", {"file_id": fid})
    assert not out.ok and out.error["code"] == "tool_failure"
    assert "model exploded" not in out.error["message"]  # internals are logged, not returned
    assert "model exploded" in caplog.text


def test_fault_switch_fails_next_call_only(setup):
    d, store, sid, fid = setup
    store.set_fail_next_tool(sid)
    out = d.dispatch(sid, "predict_batch", {"file_id": fid})
    assert not out.ok and out.error["code"] == "tool_failure"
    assert "result_id" not in out.result
    assert d.dispatch(sid, "predict_batch", {"file_id": fid}).ok


def test_fault_switch_is_per_session(setup):
    d, store, sid, fid = setup
    other = new_session_id()
    store.set_fail_next_tool(other)
    assert d.dispatch(sid, "predict_batch", {"file_id": fid}).ok
    assert store.fail_next_tool_armed(other)


def test_dispatch_respects_session_isolation(setup):
    d, store, sid, fid = setup
    other = new_session_id()
    out = d.dispatch(other, "predict_batch", {"file_id": fid})
    assert out.error["code"] == "unknown_file"
    rid = d.dispatch(sid, "predict_batch", {"file_id": fid}).result_id
    assert d.dispatch(other, "get_result", {"result_id": rid}).error["code"] == "unknown_result"


def test_inline_record_through_dispatcher(setup):
    d, store, sid, _ = setup
    out = d.dispatch(sid, "predict_record", {"record": make_record(Entropy=1.6)})
    assert out.ok and out.result["predicted_class"] == "goodware"
    rec = make_record()
    del rec["Size"]
    out = d.dispatch(sid, "predict_record", {"record": rec})
    assert out.error["code"] == "invalid_record" and "Size" in out.error["message"]


def test_schema_errors_helper():
    schema = TOOL_SPECS[2].input_schema
    assert schema_errors({"file_id": "f"}, schema) == []
    assert schema_errors({"file_id": "f", "min_accuracy": 98}, schema) == []
    assert schema_errors({}, schema) == ["input.file_id is required"]
