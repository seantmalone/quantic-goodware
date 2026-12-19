import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from goodware.ml.mlp import TorchMLPClassifier
from goodware.ml.models import build_pipeline
from ml_synthetic import split_xy, synthetic_frame

SMALL = {"hidden_sizes": (16,), "max_epochs": 6, "batch_size": 64, "patience": 3}


@pytest.fixture(scope="module")
def data():
    return split_xy(synthetic_frame(300, seed=2))


def test_mlp_pipeline_trains(data):
    X, y = data
    pipe = build_pipeline("mlp", "numeric_text", SMALL).fit(X, y)
    p = pipe.predict_proba(X)[:, 1]
    assert roc_auc_score(y, p) > 0.9
    np.testing.assert_array_equal(pipe.predict(X), (p >= 0.5).astype(int))
    mlp = pipe.named_steps["model"]
    assert 1 <= mlp.n_epochs_ <= SMALL["max_epochs"]
    assert all(isinstance(w, np.ndarray) for pair in mlp.weights_ for w in pair)


def test_mlp_is_deterministic_for_a_seed(data):
    X, y = data
    a = build_pipeline("mlp", "numeric_text", SMALL).fit(X, y).predict_proba(X)
    b = build_pipeline("mlp", "numeric_text", SMALL).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    c = build_pipeline("mlp", "numeric_text", {**SMALL, "random_state": 7}).fit(X, y)
    assert not np.array_equal(a, c.predict_proba(X))


def test_mlp_dense_and_sparse_agree_and_pickles():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    dense = TorchMLPClassifier(**SMALL).fit(X, y)
    sparse = clone(dense).fit(sp.csr_matrix(X), y)
    np.testing.assert_allclose(dense.predict_proba(X), sparse.predict_proba(X), atol=1e-6)
    restored = pickle.loads(pickle.dumps(dense))
    np.testing.assert_array_equal(restored.predict_proba(X), dense.predict_proba(X))


def test_mlp_early_stopping_on_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 20)).astype(np.float32)
    y = rng.integers(0, 2, 300)
    m = TorchMLPClassifier(hidden_sizes=(64,), max_epochs=60, patience=2, learning_rate=1e-2)
    m.fit(X, y)
    assert m.n_epochs_ < 60
    assert m.best_epoch_ == min(
        range(1, m.n_epochs_ + 1), key=lambda e: m.history_[e - 1]["val_loss"]
    )


def test_mlp_rejects_wrong_labels():
    with pytest.raises(ValueError):
        TorchMLPClassifier(**SMALL).fit(np.zeros((10, 2)), np.array([0, 2] * 5))
