"""Metric helpers shared by training, final evaluation and the tools.

AUC is computed from continuous malware-class scores, never from predicted labels. Accuracy
and the confusion matrix use the frozen threshold: predict malware when score >= threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, make_scorer, roc_auc_score

from goodware.data.schema import CLASS_NAMES

THRESHOLD = 0.5


def labels_at_threshold(scores, threshold: float = THRESHOLD) -> np.ndarray:
    return (np.asarray(scores, dtype=np.float64) >= threshold).astype(np.int64)


def binary_metrics(y_true, scores, threshold: float = THRESHOLD) -> dict[str, Any]:
    """AUC, accuracy and a labeled confusion matrix for 0/1 labels and malware scores.

    ``confusion_matrix.matrix`` has rows = true class, columns = predicted class, both in the
    order of ``labels`` (goodware, malware). If only one true class is present, ``auc`` is None
    and ``auc_undefined_reason`` explains why.
    """
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y_true and scores must be 1-D arrays of the same length")
    if len(y) == 0:
        raise ValueError("no samples")
    if not set(np.unique(y)) <= set(CLASS_NAMES):
        raise ValueError(f"labels must be in {sorted(CLASS_NAMES)}")
    pred = labels_at_threshold(s, threshold)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    present = sorted(int(v) for v in np.unique(y))
    out: dict[str, Any] = {
        "n": int(len(y)),
        "class_counts": {CLASS_NAMES[k]: int((y == k).sum()) for k in CLASS_NAMES},
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "auc": None,
        "auc_undefined_reason": None,
        "confusion_matrix": {
            "rows": "true class",
            "columns": "predicted class",
            "labels": [CLASS_NAMES[0], CLASS_NAMES[1]],
            "matrix": cm.astype(int).tolist(),
        },
        "counts": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
        "positive_class": CLASS_NAMES[1],
    }
    if len(present) < 2:
        out["auc_undefined_reason"] = (
            f"AUC is undefined: only one true class ({CLASS_NAMES[present[0]]}) is present"
        )
    else:
        out["auc"] = float(roc_auc_score(y, s))
    return out


def _accuracy_at_threshold(y_true, y_score) -> float:
    return float(accuracy_score(y_true, labels_at_threshold(y_score)))


# Scorers for cross-validation: both read the malware-class probability.
SCORERS = {
    "auc": make_scorer(roc_auc_score, response_method="predict_proba"),
    "accuracy": make_scorer(_accuracy_at_threshold, response_method="predict_proba"),
}


def mean_sd(values) -> dict[str, float]:
    """Mean and population SD (ddof=0, the convention of scikit-learn's ``std_test_score``)."""
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=0))}
