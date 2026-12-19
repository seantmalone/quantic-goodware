import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def train():
    spec = importlib.util.spec_from_file_location("train_module", ROOT / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def result(auc, acc, rss=200.0, latency=50.0, size=1_000_000):
    return {
        "selected": {"auc": {"mean": auc, "sd": 0.001}, "accuracy": {"mean": acc, "sd": 0.002}},
        "production": {
            "peak_rss_mb_load_and_predict_1000": rss,
            "latency_ms_per_1000_rows": latency,
            "serialized_bytes": size,
        },
    }


def test_clear_auc_winner(train):
    d = train.select({"a": result(0.999, 0.98), "b": result(0.995, 0.99)})
    assert d["model"] == "a" and d["decided_by"] == "auc" and d["near_tied"] == ["a"]


def test_near_tie_broken_by_accuracy(train):
    d = train.select({"a": result(0.9990, 0.980), "b": result(0.9985, 0.990)})
    assert d["model"] == "b" and d["decided_by"] == "accuracy"
    assert set(d["near_tied"]) == {"a", "b"}


def test_double_tie_broken_by_production(train):
    d = train.select(
        {
            "a": result(0.9990, 0.9900, rss=300, latency=10),
            "b": result(0.9989, 0.9899, rss=180, latency=90),
            "c": result(0.9989, 0.9899, rss=400, latency=1),  # over the memory ceiling
        }
    )
    assert d["model"] == "b" and d["decided_by"] == "production"


def test_production_tie_break_uses_margins_not_buckets(train):
    # 186.9 vs 191.5 MB is within the 10 MB margin; 100 vs 105 ms within 10%: size decides.
    d = train.select(
        {
            "a": result(0.9990, 0.9900, rss=186.9, latency=105, size=2_000_000),
            "b": result(0.9990, 0.9900, rss=191.5, latency=100, size=1_000_000),
        }
    )
    assert d["model"] == "b"
    # A clear latency difference decides before size.
    d = train.select(
        {
            "a": result(0.9990, 0.9900, rss=186.9, latency=50, size=2_000_000),
            "b": result(0.9990, 0.9900, rss=191.5, latency=100, size=1_000_000),
        }
    )
    assert d["model"] == "a"


def test_light_imports():
    """The web app imports the wrapper without pulling in torch or the boosting libraries."""
    code = (
        "import sys, goodware.ml.artifact, goodware.ml.metrics, goodware.ml.features,"
        " goodware.ml.models;"
        "heavy = {'torch', 'xgboost', 'lightgbm', 'catboost'} & set(sys.modules);"
        "print(sorted(heavy)); sys.exit(1 if heavy else 0)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
