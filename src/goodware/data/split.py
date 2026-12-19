"""Group-aware stratified hold-out split."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
HOLDOUT_FOLDS = 5  # one fold of five = 20% hold-out


def holdout_split(
    labels: np.ndarray, groups: np.ndarray, *, n_splits: int = HOLDOUT_FOLDS, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (dev_idx, holdout_idx) positions.

    The hold-out is the first test fold of ``StratifiedGroupKFold(n_splits, shuffle=True,
    random_state=seed)``: about 1/n_splits of the rows, class proportions approximately
    preserved, and every group entirely on one side.
    """
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dev_idx, hold_idx = next(cv.split(np.zeros(len(labels)), labels, groups))
    return np.sort(dev_idx), np.sort(hold_idx)
