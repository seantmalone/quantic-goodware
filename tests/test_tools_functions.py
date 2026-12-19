import json
from fractions import Fraction

import numpy as np
import pytest

from goodware.data.schema import LABEL
from goodware.tools import functions as fn
from goodware.tools import metrics
from goodware.tools.fakes import FakeModel, csv_bytes, make_record, make_rows
from goodware.tools.store import SessionStore, new_session_id


@pytest.fixture
def env(tmp_path):
    store = SessionStore(tmp_path / "store")
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "malware_1.json").write_text(json.dumps(make_record()))
    (examples / "broken.json").write_text(json.dumps({"Size": 1}))
    return FakeModel(), store, new_session_id(), examples


def upload(store, sid, rows, with_label=True):
    return store.save_upload(sid, "f.csv", csv_bytes(rows, with_label=with_label)).file_id


def size(payload) -> int:
    return len(json.dumps(payload))


# --- metrics against hand-computed values ----------------------------------------------


def test_confusion_accuracy_auc_known_values():
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([1, 0, 1, 1, 0])
    s = np.array([0.9, 0.4, 0.8, 0.7, 0.1])
    c = metrics.confusion_counts(y, p)
    assert c == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert metrics.accuracy(y, p) == (3, 5)
    auc, reason = metrics.auc_or_reason(y, s)
    # pairs (pos, neg): 0.9>0.7,0.9>0.1,0.4<0.7,0.4>0.1,0.8>0.7,0.8>0.1 -> 5/6
    assert auc == pytest.approx(5 / 6) and reason is None
    assert metrics.outcome_codes(y, p) == ["TP", "FN", "TP", "FP", "TN"]
    assert metrics.named_confusion_matrix(c) == {
        "true_goodware": {"predicted_goodware": 1, "predicted_malware": 1},
        "true_malware": {"predicted_goodware": 1, "predicted_malware": 2},
    }


def test_auc_undefined_for_single_class():
    auc, reason = metrics.auc_or_reason(np.array([1, 1]), np.array([0.2, 0.9]))
    assert auc is None and "only one true class (malware)" in reason


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.98, Fraction(98, 100)), (98, Fraction(98, 100)), (1, Fraction(1)), (0, Fraction(0)),
     (100, Fraction(1)), (97.5, Fraction(975, 1000))],
)  # fmt: skip
def test_parse_min_accuracy(value, expected):
    assert metrics.parse_min_accuracy(value) == expected


@pytest.mark.parametrize("value", [-0.1, 100.5, float("nan"), "98", True, None])
def test_parse_min_accuracy_rejects(value):
    with pytest.raises(ValueError):
        metrics.parse_min_accuracy(value)


def test_meets_minimum_is_exact_and_inclusive():
    assert metrics.meets_minimum(98, 100, metrics.parse_min_accuracy(0.98))
    assert metrics.meets_minimum(49, 50, metrics.parse_min_accuracy(98))
    assert not metrics.meets_minimum(97, 100, metrics.parse_min_accuracy(98))
    assert not metrics.meets_minimum(0, 0, Fraction(0))


# --- predict_record ---------------------------------------------------------------------


def test_predict_record_inline(env):
    model, store, sid, ex = env
    out = fn.predict_record(model, store, sid, {"record": make_record(Entropy=7.2)})
    assert out["predicted_class"] == "malware" and out["predicted_code"] == 1
    assert out["malware_score"] == 0.9 and out["threshold"] == 0.5
    assert out["model_version"] == "fake-1" and out["sha1"] == "a" * 40
    assert "not a calibrated confidence" in out["note"]
    stored = store.load_result(sid, out["result_id"])
    assert stored["kind"] == "prediction"
    assert stored["summary"]["predicted_class"] == "malware"


def test_predict_record_goodware_and_example(env):
    model, store, sid, ex = env
    out = fn.predict_record(model, store, sid, {"record": make_record(Entropy=1.6)})
    assert out["predicted_class"] == "goodware" and out["malware_score"] == 0.2
    out = fn.predict_record(model, store, sid, {"record_ref": "example:malware_1"}, examples_dir=ex)
    assert out["source"] == "example:malware_1" and out["predicted_class"] == "malware"
    assert fn.list_examples(ex) == ["broken", "malware_1"]


@pytest.mark.parametrize(
    ("args", "code"),
    [
        ({}, "invalid_arguments"),
        ({"record": make_record(), "record_ref": "example:malware_1"}, "invalid_arguments"),
        ({"record_ref": "example:nope"}, "unknown_example"),
        ({"record_ref": "example:../../etc/passwd"}, "unknown_example"),
        ({"record_ref": "example:broken"}, "invalid_record"),
        ({"record_ref": "nonsense"}, "invalid_record_ref"),
        ({"record_ref": "file:f_000000000000#1"}, "unknown_file"),
        ({"record": {**make_record(), LABEL: 1}}, "invalid_record"),
    ],
)
def test_predict_record_errors(env, args, code):
    model, store, sid, ex = env
    with pytest.raises(fn.ToolError) as exc:
        fn.predict_record(model, store, sid, args, examples_dir=ex)
    assert exc.value.code == code


def test_predict_record_missing_features_named(env):
    model, store, sid, _ = env
    rec = make_record()
    del rec["Entropy"], rec["Machine"]
    with pytest.raises(fn.ToolError) as exc:
        fn.predict_record(model, store, sid, {"record": rec})
    assert "Entropy" in exc.value.message and "Machine" in exc.value.message
    assert model.calls == []  # the model is never called on an invalid record


def test_predict_record_from_file_row(env):
    model, store, sid, _ = env
    rows = make_rows([1, 0, 1])
    rows[2]["Size"] = "oops"
    fid = upload(store, sid, rows)
    out = fn.predict_record(model, store, sid, {"record_ref": f"file:{fid}#2"})
    assert out["predicted_class"] == "goodware" and out["source"] == f"file {fid}, row 2"
    with pytest.raises(fn.ToolError) as exc:
        fn.predict_record(model, store, sid, {"record_ref": f"file:{fid}#3"})
    assert exc.value.code == "invalid_row" and "Size" in exc.value.message
    with pytest.raises(fn.ToolError) as exc:
        fn.predict_record(model, store, sid, {"record_ref": f"file:{fid}#4"})
    assert exc.value.code == "row_out_of_range"


def test_long_text_is_not_echoed(env):
    model, store, sid, _ = env
    out = fn.predict_record(
        model, store, sid, {"record": make_record(ImportedSymbols="getprocaddress " * 7000)}
    )
    assert size(out) < 1000


# --- predict_batch ----------------------------------------------------------------------


def test_predict_batch_counts_invalid_rows_and_bounds_output(env):
    model, store, sid, _ = env
    rows = make_rows([1, 0] * 30)
    rows[4]["Size"] = ""
    rows[7]["Entropy"] = "x"
    for r in rows:
        r["ImportedSymbols"] = "sym " * 2000
    fid = upload(store, sid, rows, with_label=False)
    out = fn.predict_batch(model, store, sid, {"file_id": fid})
    assert out["counts"] == {"malware": 29, "goodware": 29, "invalid": 2, "total": 60}
    assert len(out["first_rows"]) == 5
    assert out["first_rows"][4] == {
        "row": 5,
        "sha1": f"{4:040x}",
        "status": "invalid",
        "reason": "Size: empty (must be an integer)",
    }
    assert [p["row"] for p in out["invalid_rows_preview"]] == [5, 8]
    assert out["download_path"] == f"/results/{out['result_id']}.csv"
    assert not out["label_ignored"]
    assert size(out) < 4096
    table = store.result_csv_path(sid, out["result_id"]).read_text().splitlines()
    assert table[0] == ",".join(fn.BATCH_COLUMNS)
    assert len(table) == 61


def test_predict_batch_ignores_label(env):
    model, store, sid, _ = env
    fid = upload(store, sid, make_rows([1, 0]))
    out = fn.predict_batch(model, store, sid, {"file_id": fid})
    assert out["label_ignored"] and "ignored" in out["label_note"]


def test_predict_batch_unknown_file(env):
    model, store, sid, _ = env
    with pytest.raises(fn.ToolError) as exc:
        fn.predict_batch(model, store, sid, {"file_id": "f_123456789abc"})
    assert exc.value.code == "unknown_file"


# --- evaluate_labeled -------------------------------------------------------------------


def test_evaluate_labeled_metrics_and_min_accuracy(env):
    model, store, sid, _ = env
    labels = [1] * 6 + [0] * 4
    rows = make_rows(labels, flip={0, 7})  # one FN, one FP
    rows[9][LABEL] = "7"  # invalid label -> invalid row
    fid = upload(store, sid, rows)
    out = fn.evaluate_labeled(model, store, sid, {"file_id": fid, "min_accuracy": 75})
    assert out["samples"] == {"total": 10, "evaluated": 9, "invalid": 1}
    assert (out["tp"], out["fn"], out["fp"], out["tn"]) == (5, 1, 1, 2)
    assert out["confusion_matrix"]["true_malware"] == {
        "predicted_goodware": 1,
        "predicted_malware": 5,
    }
    assert out["correct"] == 7 and out["accuracy"] == round(7 / 9, 6)
    assert out["auc"] is not None and "auc_undefined_reason" not in out
    assert out["class_mapping"] == {"0": "goodware", "1": "malware"}
    assert out["min_accuracy"] == 0.75 and out["meets_min_accuracy"] is True
    out2 = fn.evaluate_labeled(model, store, sid, {"file_id": fid, "min_accuracy": 0.8})
    assert out2["meets_min_accuracy"] is False
    out3 = fn.evaluate_labeled(model, store, sid, {"file_id": fid})
    assert "meets_min_accuracy" not in out3 and "min_accuracy" not in out3
    assert size(out) < 4096


def test_evaluate_labeled_threshold_is_inclusive(env):
    model, store, sid, _ = env
    fid = upload(store, sid, make_rows([1, 1, 0, 0], flip={0}))
    out = fn.evaluate_labeled(model, store, sid, {"file_id": fid, "min_accuracy": 0.75})
    assert out["accuracy"] == 0.75 and out["meets_min_accuracy"] is True


def test_evaluate_single_class_file(env):
    model, store, sid, _ = env
    fid = upload(store, sid, make_rows([1, 1, 1], flip={2}))
    out = fn.evaluate_labeled(model, store, sid, {"file_id": fid})
    assert out["auc"] is None and "only one true class (malware)" in out["auc_undefined_reason"]
    assert out["accuracy"] == round(2 / 3, 6) and out["fn"] == 1


def test_evaluate_missing_label_asks_for_labeled_file(env):
    model, store, sid, _ = env
    fid = upload(store, sid, make_rows([1, 0]), with_label=False)
    with pytest.raises(fn.ToolError) as exc:
        fn.evaluate_labeled(model, store, sid, {"file_id": fid})
    assert exc.value.code == "missing_label" and "labeled CSV" in exc.value.message


def test_evaluate_all_rows_invalid(env):
    model, store, sid, _ = env
    rows = make_rows([1, 0])
    for r in rows:
        r["Size"] = "bad"
    fid = upload(store, sid, rows)
    with pytest.raises(fn.ToolError) as exc:
        fn.evaluate_labeled(model, store, sid, {"file_id": fid})
    assert exc.value.code == "no_valid_rows" and "row 1: Size" in exc.value.message


def test_evaluate_rejects_bad_min_accuracy(env):
    model, store, sid, _ = env
    fid = upload(store, sid, make_rows([1, 0]))
    with pytest.raises(fn.ToolError) as exc:
        fn.evaluate_labeled(model, store, sid, {"file_id": fid, "min_accuracy": 150})
    assert exc.value.code == "invalid_min_accuracy"


# --- get_result -------------------------------------------------------------------------


def test_get_result_filters(env):
    model, store, sid, _ = env
    rows = make_rows([1] * 6 + [0] * 4, flip={0, 1, 7})
    rows[9]["Size"] = ""
    fid = upload(store, sid, rows)
    ev = fn.evaluate_labeled(model, store, sid, {"file_id": fid})
    rid = ev["result_id"]
    out = fn.get_result(model, store, sid, {"result_id": rid, "outcome": "false_negative"})
    assert out["total_matches"] == 2 and [r["row"] for r in out["rows"]] == [1, 2]
    assert out["rows"][0]["true_class"] == "malware"
    assert out["rows"][0]["predicted_class"] == "goodware" and out["rows"][0]["outcome"] == "FN"
    assert out["summary"]["fn"] == 2 and out["outcome_codes"]["FN"] == "false_negative"
    out = fn.get_result(model, store, sid, {"result_id": rid, "status": "invalid"})
    assert out["total_matches"] == 1 and "Size" in out["rows"][0]["reason"]
    out = fn.get_result(model, store, sid, {"result_id": rid, "row_numbers": [3, 8], "limit": 1})
    assert out["total_matches"] == 2 and out["returned"] == 1
    out = fn.get_result(model, store, sid, {"result_id": rid, "predicted_class": "malware"})
    assert out["total_matches"] == 5


def test_get_result_bounds_and_errors(env):
    model, store, sid, _ = env
    fid = upload(store, sid, make_rows([1] * 80), with_label=False)
    batch = fn.predict_batch(model, store, sid, {"file_id": fid})
    out = fn.get_result(model, store, sid, {"result_id": batch["result_id"], "limit": 50})
    assert out["total_matches"] == 80 and size(out) <= fn.GET_RESULT_MAX_BYTES
    for args, code in [
        ({"result_id": batch["result_id"], "limit": 51}, "invalid_limit"),
        ({"result_id": batch["result_id"], "outcome": "false_negative"}, "invalid_filter"),
        ({"result_id": "r_000000000000"}, "unknown_result"),
    ]:
        with pytest.raises(fn.ToolError) as exc:
            fn.get_result(model, store, sid, args)
        assert exc.value.code == code
