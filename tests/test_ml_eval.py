"""eval.py end to end on synthetic files in a temporary directory (never the real data)."""

import importlib.util
import json
from pathlib import Path

import pytest

from goodware.ml.artifact import load_production
from ml_synthetic import synthetic_frame

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def env(tmp_path, monkeypatch):
    ev = _load("eval_module", ROOT / "eval.py")
    (tmp_path / "data").mkdir()
    (tmp_path / "reports").mkdir()
    synthetic_frame(300, seed=5).to_csv(tmp_path / "data" / "dev.csv", index=False)
    synthetic_frame(120, seed=6).to_csv(tmp_path / "data" / "holdout.csv", index=False)
    selection = {
        "model": "decision_tree",
        "display": "Decision Tree",
        "feature_set": "numeric_text",
        "feature_set_description": "test",
        "hyperparameters": {"max_depth": 4},
        "fixed_settings": {"random_state": 42},
        "threshold": 0.5,
        "threshold_rule": "malware when score >= threshold",
    }
    monkeypatch.setattr(ev, "SELECTION", tmp_path / "reports" / "selection.json")
    monkeypatch.setattr(ev, "HOLDOUT_REPORT", tmp_path / "reports" / "holdout.json")
    monkeypatch.setattr(ev, "DEV_CSV", tmp_path / "data" / "dev.csv")
    monkeypatch.setattr(ev, "HOLDOUT_CSV", tmp_path / "data" / "holdout.csv")
    monkeypatch.setattr(ev, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    return ev, tmp_path, selection


def test_refuses_without_selection(env):
    ev, _, _ = env
    with pytest.raises(SystemExit, match="selection.json not found"):
        ev.main([])


def test_scores_once_and_writes_artifact(env):
    ev, tmp, selection = env
    (tmp / "reports" / "selection.json").write_text(json.dumps(selection))
    ev.main([])
    report = json.loads((tmp / "reports" / "holdout.json").read_text())
    m = report["metrics"]
    assert m["n"] == 120 and 0.5 < m["auc"] <= 1.0
    assert m["confusion_matrix"]["labels"] == ["goodware", "malware"]
    assert sum(map(sum, m["confusion_matrix"]["matrix"])) == 120
    model = load_production(tmp / "models" / "production.joblib")
    assert model.info.model_version == report["model_version"]
    assert model.info.model_name == "decision_tree"
    meta = json.loads((tmp / "models" / "production.json").read_text())
    assert meta["hyperparameters"] == {"max_depth": 4}
    assert meta["dataset"]["holdout_sha256"] == report["holdout"]["sha256"]

    # A second run is refused unless forced.
    with pytest.raises(SystemExit, match="already exists"):
        ev.main([])
    ev.main(["--force"])
    again = json.loads((tmp / "reports" / "holdout.json").read_text())
    assert again["metrics"] == m  # deterministic refit gives the same scores

    # The parity check's in-container routine agrees with the report.
    parity = _load("parity_module", ROOT / "scripts" / "check_artifact_parity.py")
    result = parity.inside(tmp)
    assert result["ok"], result
    assert result["auc_abs_diff"] == 0.0 and result["confusion_matrix_equal"]
