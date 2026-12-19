"""Early stopping on an inner validation split of the training data an estimator is given.

Used by the gradient-boosted models (XGBoost, LightGBM, CatBoost) and the PyTorch MLP. Inside
cross-validation the estimator only ever sees the training folds, so the inner validation
split is carved out of them and the outer validation fold stays untouched.

The inner split is stratified and group-aware on *identical feature vectors*: the estimator is
not given ``SHA1``, but repeated files have identical feature rows, so grouping rows by a hash
of their transformed features keeps duplicates on one side of the inner split (otherwise
early stopping would be judged partly on rows the model was trained on).

Following scikit-learn's ``HistGradientBoostingClassifier(early_stopping=True)``, the model
kept is the one trained on the inner-training part, at the best inner-validation iteration;
it is not refitted on the full training data.
"""

from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.validation import check_is_fitted


def feature_row_groups(X) -> np.ndarray:
    """Integer group id per row; rows with identical feature values share an id."""
    if sp.issparse(X):
        X = sp.csr_matrix(X)
        X.sort_indices()
        keys = [
            hashlib.blake2b(
                X.indices[s:e].tobytes() + X.data[s:e].tobytes(), digest_size=16
            ).hexdigest()
            for s, e in zip(X.indptr[:-1], X.indptr[1:], strict=True)
        ]
    else:
        A = np.ascontiguousarray(np.asarray(X))
        keys = [hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest() for row in A]
    _, first, inverse = np.unique(np.array(keys), return_index=True, return_inverse=True)
    # Number groups by first appearance so the ids do not depend on the hash values (dense and
    # sparse versions of the same data give the same ids, hence the same split).
    order = np.argsort(np.argsort(first))
    return order[inverse]


def inner_validation_split(
    X, y, *, validation_fraction: float, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """(fit_idx, val_idx): about ``validation_fraction`` of rows for validation, stratified on
    ``y`` and with identical feature rows kept together."""
    n_splits = max(2, round(1 / validation_fraction))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fit_idx, val_idx = next(cv.split(np.zeros(len(y)), y, feature_row_groups(X)))
    return fit_idx, val_idx


def _rows(X, idx):
    return X[idx] if sp.issparse(X) or isinstance(X, np.ndarray) else np.asarray(X)[idx]


class EarlyStoppingBooster(ClassifierMixin, BaseEstimator):
    """Wrap an XGBoost, LightGBM or CatBoost classifier with inner-split early stopping.

    ``max_rounds`` caps the number of trees; training stops when the inner-validation log
    loss has not improved for ``stopping_rounds`` rounds, and the best iteration is used for
    prediction. Hyperparameters of the wrapped model are set as ``estimator__<name>``.
    """

    def __init__(
        self,
        estimator=None,
        library: str = "lightgbm",
        max_rounds: int = 3000,
        stopping_rounds: int = 50,
        validation_fraction: float = 0.1,
        random_state: int = 42,
    ):
        self.estimator = estimator
        self.library = library
        self.max_rounds = max_rounds
        self.stopping_rounds = stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        fit_idx, val_idx = inner_validation_split(
            X, y, validation_fraction=self.validation_fraction, random_state=self.random_state
        )
        Xf, yf, Xv, yv = _rows(X, fit_idx), y[fit_idx], _rows(X, val_idx), y[val_idx]
        est = clone(self.estimator)
        if self.library == "xgboost":
            est.set_params(n_estimators=self.max_rounds, early_stopping_rounds=self.stopping_rounds)
            est.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
            self.best_iteration_ = int(est.best_iteration) + 1
        elif self.library == "lightgbm":
            import lightgbm

            est.set_params(n_estimators=self.max_rounds)
            est.fit(
                Xf,
                yf,
                eval_X=(Xv,),
                eval_y=(yv,),
                eval_metric="binary_logloss",
                callbacks=[lightgbm.early_stopping(self.stopping_rounds, verbose=False)],
            )
            self.best_iteration_ = int(est.best_iteration_)
        elif self.library == "catboost":
            est.set_params(iterations=self.max_rounds)
            est.fit(
                Xf,
                yf,
                eval_set=(Xv, yv),
                early_stopping_rounds=self.stopping_rounds,
                use_best_model=True,
            )
            self.best_iteration_ = int(est.get_best_iteration()) + 1
        else:
            raise ValueError(f"unknown library {self.library!r}")
        self.estimator_ = est
        self.classes_ = np.asarray(est.classes_)
        self.n_features_in_ = X.shape[1]
        self.inner_split_ = {"fit_rows": len(fit_idx), "validation_rows": len(val_idx)}
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)[:, list(self.classes_).index(1)]
        return (proba >= 0.5).astype(np.int64)
