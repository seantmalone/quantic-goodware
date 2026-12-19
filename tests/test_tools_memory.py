"""Bounded memory: chunked inference, one heavy call at a time, memory released afterwards."""

import csv
import io
import threading
import time

import numpy as np
import pandas as pd
import pytest

from goodware.data import validation
from goodware.tools import functions as fn
from goodware.tools import memory
from goodware.tools.fakes import FakeModel, csv_bytes, make_rows
from goodware.tools.registry import ToolDispatcher
from goodware.tools.store import SessionStore, new_session_id

LABELS = [1, 0, 1, 1, 0, 0, 1]
FLIP = {1, 4}


@pytest.fixture
def setup(tmp_path):
    store = SessionStore(tmp_path / "store")
    sid = new_session_id()
    file_id = store.save_upload(sid, "f.csv", csv_bytes(make_rows(LABELS, flip=FLIP))).file_id
    return store, sid, file_id


# --- chunked inference ----------------------------------------------------------------


def test_infer_scores_in_chunks_and_matches_one_call(monkeypatch):
    rows = make_rows(LABELS, flip=FLIP)
    vf = validation.validate_csv(csv_bytes(rows), use_label=True)
    whole = FakeModel()
    expected = (whole.predict_proba(vf.features), whole.predict(vf.features))

    monkeypatch.setattr(fn, "INFER_CHUNK_ROWS", 3)
    model = FakeModel()
    scores, classes = fn._infer(model, vf.features)
    # predict_proba is called once per chunk by _infer and once more inside predict()
    assert model.calls == [3, 3, 3, 3, 1, 1]
    assert np.array_equal(scores, expected[0]) and np.array_equal(classes, expected[1])


def test_evaluation_is_identical_for_any_chunk_size(setup, monkeypatch):
    store, sid, file_id = setup
    drop = {"result_id", "download_path"}
    outs = []
    for chunk in (1, 2, 1000):
        monkeypatch.setattr(fn, "INFER_CHUNK_ROWS", chunk)
        out = fn.evaluate_labeled(FakeModel(), store, sid, {"file_id": file_id})
        table = store.result_csv_path(sid, out["result_id"]).read_text()
        outs.append(({k: v for k, v in out.items() if k not in drop}, table))
    assert outs[0] == outs[1] == outs[2]
    assert outs[0][0]["fp"] + outs[0][0]["fn"] == len(FLIP)


def test_batch_is_identical_for_any_chunk_size(setup, monkeypatch):
    store, sid, file_id = setup
    tables = []
    for chunk in (1, 1000):
        monkeypatch.setattr(fn, "INFER_CHUNK_ROWS", chunk)
        out = fn.predict_batch(FakeModel(), store, sid, {"file_id": file_id})
        tables.append(store.result_csv_path(sid, out["result_id"]).read_text())
    assert tables[0] == tables[1]


# --- heavy-call lock and memory release -------------------------------------------------


def test_heavy_call_runs_one_at_a_time_and_releases(monkeypatch):
    released = []
    monkeypatch.setattr(memory, "release_memory", lambda: released.append(1) or True)
    active, overlap = [0], []

    def work():
        with memory.heavy_call():
            active[0] += 1
            overlap.append(active[0])
            time.sleep(0.02)
            active[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max(overlap) == 1
    assert len(released) == 4


def test_heavy_call_releases_lock_and_memory_on_error(monkeypatch):
    released = []
    monkeypatch.setattr(memory, "release_memory", lambda: released.append(1) or True)
    with pytest.raises(RuntimeError), memory.heavy_call():
        raise RuntimeError("boom")
    assert released == [1]
    assert not memory._HEAVY_LOCK.locked()


def test_release_memory_without_glibc(monkeypatch):
    monkeypatch.setattr(memory, "_MALLOC_TRIM", None)
    assert memory.release_memory() is False
    calls = []
    monkeypatch.setattr(memory, "_MALLOC_TRIM", lambda pad: calls.append(pad))
    assert memory.release_memory() is True and calls == [0]


def test_malloc_trim_lookup_is_guarded():
    assert memory._load_malloc_trim("libdoes-not-exist.so.9") is None


def test_dispatched_tools_and_uploads_hold_the_heavy_lock(setup, monkeypatch):
    store, sid, file_id = setup
    seen = []
    real_infer, real_read = fn._infer, validation.read_csv_bytes

    def infer(model, features):
        seen.append(("tool", memory._HEAVY_LOCK.locked()))
        return real_infer(model, features)

    def read(data, **kwargs):
        seen.append(("upload", memory._HEAVY_LOCK.locked()))
        return real_read(data, **kwargs)

    monkeypatch.setattr(fn, "_infer", infer)
    monkeypatch.setattr("goodware.tools.store.read_csv_bytes", read)
    out = ToolDispatcher(FakeModel(), store).dispatch(sid, "evaluate_labeled", {"file_id": file_id})
    assert out.ok
    store.save_upload(sid, "g.csv", csv_bytes(make_rows([0, 1])))
    assert seen == [("tool", True), ("upload", True)]
    assert not memory._HEAVY_LOCK.locked()


# --- CSV parsing without a whole-text copy ----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "a,b\r\n1,2\r\n3,4\r\n",
        '\ufeffa,b\n1,"x\r\ny"\n',
        'a,b\n"q,1"," lead"\n',
        "a,b\n1,é ü 漢\n",
    ],
)
def test_read_csv_bytes_parses_like_a_string_buffer(text):
    old = pd.read_csv(
        io.StringIO(text.encode().decode("utf-8-sig")),
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        engine="python",
        quoting=csv.QUOTE_MINIMAL,
    )
    new = validation.read_csv_bytes(text.encode())
    assert list(new.columns) == list(old.columns)
    assert new.values.tolist() == old.values.tolist()


def test_read_csv_bytes_still_rejects_bare_cr_and_binary():
    with pytest.raises(validation.FileValidationError) as exc:
        validation.read_csv_bytes(b"a,b\r1,2\r")
    assert exc.value.issue.code == "not_csv"
    with pytest.raises(validation.FileValidationError) as exc:
        validation.read_csv_bytes(b"a,b\n1,\x002\n")
    assert "binary" in exc.value.issue.message
