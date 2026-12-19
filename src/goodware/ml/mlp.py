"""A PyTorch multilayer perceptron with a scikit-learn classifier interface.

- Training uses PyTorch (imported lazily inside ``fit``): mini-batch Adam on binary
  cross-entropy, ReLU hidden layers with dropout, early stopping on an inner stratified split
  of the training data it is given (so inside cross-validation it never sees the validation
  fold), restoring the weights of the best inner-validation epoch.
- The fitted weights are stored as NumPy arrays and inference is a NumPy forward pass, so a
  fitted model can be pickled and used without PyTorch installed.
- Accepts dense arrays or SciPy sparse matrices (sparse mini-batches are densified one batch at
  a time).
- Deterministic for a fixed ``random_state`` on CPU with ``n_threads=1`` (seeded weight
  initialisation, inner split, batch order and dropout).

The inner split is stratified but not group-aware: the estimator is not given ``SHA1``, so a
file repeated within the training fold can fall on both sides of the inner split. This only
affects when training stops, never the cross-validation scores.
"""

from __future__ import annotations

import contextlib
import sys

import numpy as np
import scipy.sparse as sp
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted


def _import_torch():
    """Import torch. On macOS, load xgboost/lightgbm first if installed: importing torch
    before them and then fitting them in the same process aborts on duplicate libomp."""
    if sys.platform == "darwin":
        for name in ("xgboost", "lightgbm"):
            with contextlib.suppress(ImportError):
                __import__(name)
    import torch

    return torch


def _rows(X, idx: np.ndarray) -> np.ndarray:
    part = X[idx]
    if sp.issparse(part):
        part = part.toarray()
    return np.asarray(part, dtype=np.float32)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Binary MLP classifier (labels 0/1). ``predict_proba[:, 1]`` is the positive-class score."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 40,
        patience: int = 4,
        validation_fraction: float = 0.1,
        random_state: int = 42,
        n_threads: int = 1,
    ):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.n_threads = n_threads

    def fit(self, X, y):
        torch = _import_torch()
        y = np.asarray(y).astype(np.int64)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError(f"TorchMLPClassifier needs labels {{0, 1}}, got {self.classes_}")
        if not sp.issparse(X):
            X = np.asarray(X, dtype=np.float32)
        else:
            X = sp.csr_matrix(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]

        torch.set_num_threads(self.n_threads)
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        idx = np.arange(X.shape[0])
        fit_idx, val_idx = train_test_split(
            idx, test_size=self.validation_fraction, stratify=y, random_state=self.random_state
        )

        layers: list = []
        width = self.n_features_in_
        for h in self.hidden_sizes:
            layers += [torch.nn.Linear(width, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout)]
            width = h
        layers.append(torch.nn.Linear(width, 1))
        net = torch.nn.Sequential(*layers)
        opt = torch.optim.Adam(
            net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()

        X_val = torch.from_numpy(_rows(X, val_idx))
        y_val = torch.from_numpy(y[val_idx].astype(np.float32))
        best_loss, best_state, stale = np.inf, None, 0
        self.history_: list[dict] = []
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            order = rng.permutation(fit_idx)
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                b = order[start : start + self.batch_size]
                xb = torch.from_numpy(_rows(X, b))
                yb = torch.from_numpy(y[b].astype(np.float32))
                opt.zero_grad()
                loss = loss_fn(net(xb).squeeze(1), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(net(X_val).squeeze(1), y_val))
            self.history_.append(
                {"epoch": epoch, "train_loss": total / len(fit_idx), "val_loss": val_loss}
            )
            if val_loss < best_loss - 1e-6:
                best_loss, stale, self.best_epoch_ = val_loss, 0, epoch
                best_state = [p.detach().clone() for p in net.parameters()]
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.n_epochs_ = len(self.history_)
        params = best_state if best_state is not None else list(net.parameters())
        arrays = [p.detach().cpu().numpy().astype(np.float32) for p in params]
        # Linear layers in order: (weight [out, in], bias [out]) pairs.
        self.weights_ = [
            (arrays[i].T.copy(), arrays[i + 1].copy()) for i in range(0, len(arrays), 2)
        ]
        return self

    def decision_function(self, X) -> np.ndarray:
        check_is_fitted(self, "weights_")
        if sp.issparse(X):
            h = sp.csr_matrix(X, dtype=np.float32)
        else:
            h = np.asarray(X, dtype=np.float32)
        if h.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got {h.shape[1]}")
        last = len(self.weights_) - 1
        for i, (w, b) in enumerate(self.weights_):
            h = np.asarray(h @ w, dtype=np.float32) + b
            if i < last:
                h = np.maximum(h, 0.0)
        return h[:, 0]

    def predict_proba(self, X) -> np.ndarray:
        p = expit(self.decision_function(X).astype(np.float64))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)
