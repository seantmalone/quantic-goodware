import numpy as np
import pytest
import scipy.sparse as sp

from goodware.ml.early_stopping import (
    EarlyStoppingBooster,
    feature_row_groups,
    inner_validation_split,
)
from goodware.ml.models import MODELS, build_pipeline
from ml_synthetic import split_xy, synthetic_frame


def duplicated_data(n_unique=150, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_unique, 6))
    reps = rng.integers(1, 4, size=n_unique)
    X = np.repeat(base, reps, axis=0)
    y = (X[:, 0] + 0.5 * rng.normal(size=len(X)) > 0).astype(int)
    return X, y, np.repeat(np.arange(n_unique), reps)


def test_feature_row_groups_dense_and_sparse_agree():
    X, _, true_groups = duplicated_data()
    dense = feature_row_groups(X)
    sparse = feature_row_groups(sp.csr_matrix(X))
    for g in (dense, sparse):
        # same partition of rows as the true duplicate groups
        assert len(np.unique(g)) == len(np.unique(true_groups))
        for k in np.unique(true_groups):
            assert len(np.unique(g[true_groups == k])) == 1


def test_inner_split_keeps_duplicates_together():
    X, y, groups = duplicated_data()
    fit_idx, val_idx = inner_validation_split(X, y, validation_fraction=0.1, random_state=0)
    assert not set(groups[fit_idx]) & set(groups[val_idx])
    assert 0.05 < len(val_idx) / len(y) < 0.2
    assert set(np.concatenate([fit_idx, val_idx])) == set(range(len(y)))


@pytest.mark.parametrize("model", ["lightgbm", "xgboost", "catboost"])
def test_booster_early_stops_and_is_deterministic(model):
    X, y, _ = duplicated_data(seed=1)
    spec = MODELS[model]
    params = {"learning_rate": 0.3}

    def fit():
        est = spec.build().set_params(**params)
        wrapped = spec.wrap(est).set_params(max_rounds=400, stopping_rounds=10)
        return wrapped.fit(X, y)

    a, b = fit(), fit()
    assert 1 <= a.best_iteration_ < 400
    p = a.predict_proba(X)
    assert p.shape == (len(X), 2)
    np.testing.assert_array_equal(p, b.predict_proba(X))
    np.testing.assert_array_equal(a.predict(X), (p[:, 1] >= 0.5).astype(int))


def test_booster_pipeline_on_synthetic_frame():
    X, y = split_xy(synthetic_frame(300, seed=4))
    pipe = build_pipeline("lightgbm", "numeric_text", {"learning_rate": 0.3, "num_leaves": 7})
    assert isinstance(pipe.named_steps["model"], EarlyStoppingBooster)
    pipe.fit(X, y)
    assert pipe.predict_proba(X).shape == (300, 2)
    plain = build_pipeline("lightgbm", "numeric", {"n_estimators": 5}, early_stopping=False)
    assert not isinstance(plain.named_steps["model"], EarlyStoppingBooster)
