"""scripts/make_samples.py on synthetic data (the real hold-out file is never read here)."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from goodware.data.schema import INPUT_COLUMNS, LABEL, read_raw_csv
from goodware.data.validation import validate_csv, validate_record
from goodware.tools.fakes import FakeModel, csv_bytes, make_rows
from goodware.web.samples import PRESETS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_samples.py"


@pytest.fixture(scope="module")
def make_samples():
    spec = importlib.util.spec_from_file_location("make_samples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_samples"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("make_samples", None)


@pytest.fixture(scope="module")
def raw():
    labels = [int(i % 3 != 0) for i in range(1200)]  # 2:1 malware:goodware, like the dataset
    rows = make_rows(labels, flip=set(range(0, 1200, 25)))
    for i, row in enumerate(rows):
        row["ImportedSymbols"] = "GetProcAddress LoadLibraryA " * (1 + i % 40)
    return read_raw_csv(io.BytesIO(csv_bytes(rows)))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_builds_every_file_deterministically(make_samples, raw, tmp_path):
    built = make_samples.build_samples(raw, tmp_path / "a", model=FakeModel())
    make_samples.build_samples(raw, tmp_path / "b", model=FakeModel())
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert names == sorted(
        [
            "README.md",
            "batch_unlabeled.csv",
            "batch_with_invalid_rows.csv",
            "goodware_example.json",
            "labeled_eval.csv",
            "labeled_single_class.csv",
            "malware_example.json",
            "unlabeled_for_eval.csv",
        ]
    )
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
        assert (tmp_path / "a" / name).stat().st_size < 2_000_000
    assert built.rows == {
        "labeled_eval.csv": 500,
        "labeled_single_class.csv": 100,
        "batch_unlabeled.csv": 200,
        "unlabeled_for_eval.csv": 50,
        "batch_with_invalid_rows.csv": 30,
    }
    # Every preset in the chat page finds its files.
    for preset in PRESETS:
        for name in (preset.sample, preset.example):
            if name:
                assert (tmp_path / "a" / name).exists() or (
                    tmp_path / "a" / f"{name}.json"
                ).exists()


def test_file_contents(make_samples, raw, tmp_path):
    make_samples.build_samples(raw, tmp_path, model=FakeModel())
    labeled = read(tmp_path / "labeled_eval.csv")
    assert LABEL in labeled
    counts = labeled[LABEL].value_counts()
    assert counts["1"] == round(500 * 800 / 1200) and counts["0"] == 500 - counts["1"]
    single = read(tmp_path / "labeled_single_class.csv")
    assert set(single[LABEL]) == {"1"}
    for name in ("batch_unlabeled.csv", "unlabeled_for_eval.csv", "batch_with_invalid_rows.csv"):
        frame = read(tmp_path / name)
        assert list(frame.columns) == list(INPUT_COLUMNS)
    # No row appears in two files.
    shas = []
    for name in ("labeled_eval.csv", "labeled_single_class.csv", "batch_unlabeled.csv",
                 "unlabeled_for_eval.csv", "batch_with_invalid_rows.csv"):  # fmt: skip
        shas.extend(read(tmp_path / name)["SHA1"])
    for name in ("malware_example", "goodware_example"):
        shas.append(json.loads((tmp_path / f"{name}.json").read_text())["SHA1"])
    assert len(shas) == len(set(shas))
    # Cells are copied unchanged from the source.
    source = raw.set_index("SHA1")
    batch = read(tmp_path / "batch_unlabeled.csv").set_index("SHA1")
    assert batch.equals(source.loc[batch.index, batch.columns])


def test_invalid_rows_file(make_samples, raw, tmp_path):
    make_samples.build_samples(raw, tmp_path)
    vf = validate_csv((tmp_path / "batch_with_invalid_rows.csv").read_bytes(), use_label=False)
    invalid_rows = [i + 1 for i, s in enumerate(vf.status) if s == "invalid"]
    assert invalid_rows == [3, 8, 14, 20, 26]
    assert "Size: empty" in vf.reasons[2]
    assert "'high' is not a number" in vf.reasons[7]
    readme = (tmp_path / "README.md").read_text()
    assert "Ceschin" in readme and "no executables" in readme
    assert "row 8: non-numeric text" in readme


def test_examples_are_valid_short_and_correctly_classified(make_samples, raw, tmp_path):
    model = FakeModel()
    built = make_samples.build_samples(raw, tmp_path, model=model)
    assert built.examples_checked_by_model
    for name, expected in (("malware_example", "malware"), ("goodware_example", "goodware")):
        record = json.loads((tmp_path / f"{name}.json").read_text())
        assert LABEL not in record
        frame = validate_record(record)  # passes the single-record validator
        assert len(record["ImportedSymbols"]) <= make_samples.EXAMPLE_SYMBOL_CHARS
        predicted = int(model.predict(frame)[0])
        assert {1: "malware", 0: "goodware"}[predicted] == expected
        true = raw.loc[raw["SHA1"] == record["SHA1"], LABEL].iloc[0]
        assert {"1": "malware", "0": "goodware"}[true] == expected


def test_size_budget_redraws_with_shorter_rows(make_samples, raw, tmp_path, monkeypatch):
    full = make_samples.build_samples(raw, tmp_path / "full").files["labeled_eval.csv"]
    budget = int(full * 0.9)
    monkeypatch.setattr(make_samples, "SIZE_BUDGET", budget)
    built = make_samples.build_samples(raw, tmp_path)
    assert built.caps["labeled_eval.csv"] is not None
    assert built.files["labeled_eval.csv"] <= budget
    assert "drawn from rows whose text fields total at most" in (tmp_path / "README.md").read_text()


def test_main_reports_missing_holdout(make_samples, tmp_path, capsys):
    assert make_samples.main(["--holdout", str(tmp_path / "none.csv"), "--no-model"]) == 1
    assert "not found" in capsys.readouterr().out


def test_refuses_to_run_before_the_final_evaluation(make_samples, tmp_path, monkeypatch, capsys):
    holdout = tmp_path / "holdout.csv"
    holdout.write_text("x\n")
    monkeypatch.setattr(make_samples, "HOLDOUT_REPORT", tmp_path / "missing" / "holdout.json")
    out = tmp_path / "out"
    assert make_samples.main(["--holdout", str(holdout), "--out", str(out), "--no-model"]) == 1
    assert "final hold-out evaluation" in capsys.readouterr().out
    assert not out.exists()
