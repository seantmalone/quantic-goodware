import json
import re

import numpy as np
import pytest

from goodware.data.schema import INPUT_COLUMNS, SchemaError
from goodware.ml.artifact import ModelInfo, ProductionModel, load_production, save_production
from goodware.ml.features import used_columns
from goodware.ml.models import build_pipeline
from ml_synthetic import split_xy, synthetic_frame


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    df = synthetic_frame(300, seed=3)
    X, y = split_xy(df)
    pipe = build_pipeline("decision_tree", "numeric_text", {"max_depth": 5}).fit(X, y)
    used, dropped = used_columns(pipe.named_steps["features"])
    directory = tmp_path_factory.mktemp("models")
    info = save_production(
        pipe,
        model_name="decision_tree",
        feature_columns=used,
        threshold=0.5,
        date="2026.12.18",
        metadata={"dropped_by_variance_filter": dropped, "seed": 42},
        directory=directory,
    )
    return df, pipe, info, directory


def test_round_trip_predictions_match(saved):
    df, pipe, info, directory = saved
    model = load_production(directory / "production.joblib")
    assert isinstance(model, ProductionModel)
    X = df.loc[:, list(INPUT_COLUMNS)]
    expected = pipe.predict_proba(X)[:, 1]
    np.testing.assert_array_equal(model.predict_proba(X), expected)
    np.testing.assert_array_equal(model.predict(X), (expected >= 0.5).astype(int))
    # Label (and any other extra column) is ignored, never passed to the model.
    np.testing.assert_array_equal(model.predict_proba(df), expected)
    np.testing.assert_array_equal(model.predict_proba(df.assign(Label=1 - df["Label"])), expected)


def test_model_info_contents(saved):
    _, _, info, directory = saved
    model = load_production(directory / "production.joblib")
    assert model.info == info
    assert isinstance(info, ModelInfo)
    assert re.fullmatch(r"goodware-decision-tree-2026\.12\.18-[0-9a-f]{8}", info.model_version)
    assert info.model_name == "decision_tree"
    assert info.threshold == 0.5
    assert info.class_names == {0: "goodware", 1: "malware"}
    assert info.input_columns == list(INPUT_COLUMNS) and len(info.input_columns) == 27
    assert not {"SHA1", "FirstSeenDate", "Label", "Magic"} & set(info.feature_columns)
    doc = json.loads((directory / "production.json").read_text())
    assert info.model_version.endswith(doc["artifact"]["sha256"][:8])
    assert len(doc["feature_schema"]) == 27
    types = {c["name"]: c["type"] for c in doc["feature_schema"]}
    assert types["Entropy"] == "number" and types["Size"] == "integer"
    assert types["ImportedDlls"] == "string"
    assert doc["dropped_by_variance_filter"] == ["Magic", "PE_TYPE", "SizeOfOptionalHeader"]


def test_missing_column_is_a_schema_error(saved):
    df, _, _, directory = saved
    model = load_production(directory / "production.joblib")
    with pytest.raises(SchemaError, match="ImportedDlls"):
        model.predict_proba(df.drop(columns=["ImportedDlls"]))


def test_tampered_artifact_is_refused(saved, tmp_path):
    _, _, _, directory = saved
    for name in ("production.joblib", "production.json"):
        (tmp_path / name).write_bytes((directory / name).read_bytes())
    with open(tmp_path / "production.joblib", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="SHA-256"):
        load_production(tmp_path / "production.joblib")
