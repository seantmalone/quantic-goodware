import os
import time

import pytest

from goodware.tools.fakes import csv_bytes, make_rows
from goodware.tools.store import (
    SessionStore,
    StoreError,
    UploadRejected,
    new_session_id,
    safe_filename,
)


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path, max_upload_rows=100)


def test_upload_roundtrip_and_metadata(store):
    sid = new_session_id()
    info = store.save_upload(sid, "../../etc/labeled.csv", csv_bytes(make_rows([1, 0])))
    assert info.filename == "labeled.csv"
    assert info.rows == 2 and info.has_label
    assert store.read_upload(sid, info.file_id) == csv_bytes(make_rows([1, 0]))
    assert store.list_uploads(sid) == [info]
    assert info.file_id in info.summary() and "has a Label column" in info.summary()


@pytest.mark.parametrize(
    ("data", "code"),
    [(b"", "empty_file"), (b"\x00\x01\x02", "not_csv"), (b"a,b\n1,2\n", "missing_columns")],
)
def test_upload_rejections(store, data, code):
    with pytest.raises(UploadRejected) as exc:
        store.save_upload(new_session_id(), "x.csv", data)
    assert exc.value.code == code


def test_upload_row_cap(store):
    with pytest.raises(UploadRejected) as exc:
        store.save_upload(new_session_id(), "big.csv", csv_bytes(make_rows([1] * 101)))
    assert exc.value.code == "too_many_rows"


def test_sessions_are_isolated(store):
    a, b = new_session_id(), new_session_id()
    info = store.save_upload(a, "a.csv", csv_bytes(make_rows([1])))
    rid = store.save_result(a, {"kind": "batch", "summary": {}}, "row\n1\n")
    with pytest.raises(StoreError) as exc:
        store.read_upload(b, info.file_id)
    assert exc.value.code == "unknown_file"
    with pytest.raises(StoreError) as exc:
        store.load_result(b, rid)
    assert exc.value.code == "unknown_result"
    with pytest.raises(StoreError):
        store.result_csv_path(b, rid)
    assert store.list_uploads(b) == []
    assert store.load_result(a, rid)["result_id"] == rid


@pytest.mark.parametrize("bad", ["../x", "short", "a/b" * 10, "", "x" * 65, None])
def test_session_ids_are_validated(store, bad):
    with pytest.raises(StoreError) as exc:
        store.session_dir(bad)
    assert exc.value.code == "invalid_session"


@pytest.mark.parametrize("bad", ["../f_000000000000", "f_00000000000g", "f_0000/../../x"])
def test_ids_cannot_traverse(store, bad):
    with pytest.raises(StoreError):
        store.read_upload(new_session_id(), bad)
    with pytest.raises(StoreError):
        store.load_result(new_session_id(), bad.replace("f_", "r_"))


def test_history_activity_and_fault_switch(store):
    sid = new_session_id()
    assert store.load_history(sid) == []
    store.save_history(sid, [{"role": "user", "content": "hi"}])
    assert store.load_history(sid)[0]["content"] == "hi"
    store.append_activity(sid, {"turn": 1})
    store.append_activity(sid, {"turn": 2})
    assert [r["turn"] for r in store.load_activity(sid)] == [1, 2]
    assert store.load_activity(sid, last=1) == [{"turn": 2}]
    assert not store.consume_fail_next_tool(sid)
    store.set_fail_next_tool(sid)
    assert store.fail_next_tool_armed(sid)
    assert store.consume_fail_next_tool(sid)
    assert not store.consume_fail_next_tool(sid)


def test_cleanup_expired(store):
    old, new = new_session_id(), new_session_id()
    store.save_history(old, [])
    store.save_history(new, [])
    past = time.time() - 7200
    os.utime(store.session_dir(old, create=False), (past, past))
    assert store.cleanup_expired(3600) == 1
    assert not store.session_dir(old, create=False).exists()
    assert store.session_dir(new, create=False).exists()


def test_safe_filename():
    assert safe_filename("a\nb<script>.csv") == "a_b_script_.csv"
    assert safe_filename("") == "upload.csv"
