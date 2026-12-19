import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from goodware.ml.metrics import SCORERS, binary_metrics, labels_at_threshold, mean_sd


def test_binary_metrics_hand_computed():
    # Pairs (malware, goodware): (0.35, 0.1) ok, (0.35, 0.4) wrong, (0.8, *) ok -> AUC 3/4.
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]
    m = binary_metrics(y, s)
    assert m["auc"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(0.75)  # predictions 0, 0, 0, 1
    assert m["confusion_matrix"]["labels"] == ["goodware", "malware"]
    assert m["confusion_matrix"]["rows"] == "true class"
    assert m["confusion_matrix"]["columns"] == "predicted class"
    assert m["confusion_matrix"]["matrix"] == [[2, 0], [1, 1]]
    assert m["counts"] == {
        "true_negative": 2,
        "false_positive": 0,
        "false_negative": 1,
        "true_positive": 1,
    }
    assert m["class_counts"] == {"goodware": 2, "malware": 2}
    assert m["n"] == 4 and m["auc_undefined_reason"] is None


def test_threshold_is_inclusive():
    np.testing.assert_array_equal(labels_at_threshold([0.4999, 0.5, 0.75]), [0, 1, 1])


def test_single_class_auc_undefined():
    m = binary_metrics([1, 1, 1], [0.9, 0.2, 0.6])
    assert m["auc"] is None
    assert "only one true class (malware)" in m["auc_undefined_reason"]
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["counts"]["false_negative"] == 1 and m["counts"]["true_positive"] == 2
    assert m["confusion_matrix"]["matrix"] == [[0, 0], [1, 2]]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        binary_metrics([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        binary_metrics([0, 1], [0.1])
    with pytest.raises(ValueError):
        binary_metrics([], [])


def test_scorers_use_malware_probability():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=200) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    p = model.predict_proba(X)[:, 1]
    assert SCORERS["auc"](model, X, y) == pytest.approx(roc_auc_score(y, p))
    assert SCORERS["accuracy"](model, X, y) == pytest.approx(np.mean((p >= 0.5) == y))


def test_mean_sd_is_population_sd():
    assert mean_sd([1.0, 3.0]) == {"mean": 2.0, "sd": 1.0}
