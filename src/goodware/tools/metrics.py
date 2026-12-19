"""Evaluation metrics computed in code. The positive class is malware (1)."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from sklearn.metrics import roc_auc_score

from goodware.data.schema import CLASS_NAMES, POSITIVE_CLASS

OUTCOME_NAMES = {
    "TP": "true_positive",
    "TN": "true_negative",
    "FP": "false_positive",
    "FN": "false_negative",
}


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    pos = POSITIVE_CLASS
    return {
        "tn": int(np.sum((y_true != pos) & (y_pred != pos))),
        "fp": int(np.sum((y_true != pos) & (y_pred == pos))),
        "fn": int(np.sum((y_true == pos) & (y_pred != pos))),
        "tp": int(np.sum((y_true == pos) & (y_pred == pos))),
    }


def named_confusion_matrix(counts: dict[str, int]) -> dict[str, dict[str, int]]:
    """Rows are true classes, columns predicted classes, both by name."""
    neg, pos = CLASS_NAMES[1 - POSITIVE_CLASS], CLASS_NAMES[POSITIVE_CLASS]
    return {
        f"true_{neg}": {f"predicted_{neg}": counts["tn"], f"predicted_{pos}": counts["fp"]},
        f"true_{pos}": {f"predicted_{neg}": counts["fn"], f"predicted_{pos}": counts["tp"]},
    }


def outcome_codes(y_true: np.ndarray, y_pred: np.ndarray) -> list[str]:
    out = []
    for t, p in zip(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int), strict=True):
        if t == POSITIVE_CLASS:
            out.append("TP" if p == POSITIVE_CLASS else "FN")
        else:
            out.append("FP" if p == POSITIVE_CLASS else "TN")
    return out


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int]:
    """Return (correct, total) so callers can compare exactly."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return int(np.sum(y_true == y_pred)), len(y_true)


def auc_or_reason(y_true: np.ndarray, scores: np.ndarray) -> tuple[float | None, str | None]:
    """ROC AUC from malware scores, or (None, reason) when only one true class is present."""
    present = sorted(set(np.asarray(y_true).astype(int).tolist()))
    if len(present) < 2:
        only = ", ".join(CLASS_NAMES[c] for c in present) or "none"
        return None, (
            f"AUC is undefined: the evaluated rows contain only one true class ({only}); "
            "AUC needs both goodware and malware rows."
        )
    return float(roc_auc_score(np.asarray(y_true).astype(int), np.asarray(scores))), None


def parse_min_accuracy(value: object) -> Fraction:
    """Normalise a user minimum accuracy to an exact fraction in [0, 1].

    Rule: a value from 0 to 1 inclusive is a fraction (0.98 = 98%); a value above 1 and
    up to 100 is a percentage (98 = 98%). Anything else is rejected with ValueError.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("min_accuracy must be a number (0-1 as a fraction or 1-100 as a percent)")
    if not math.isfinite(value) or value < 0 or value > 100:
        raise ValueError(
            f"min_accuracy {value} is out of range: use 0-1 (fraction) or 1-100 (percent)"
        )
    exact = Fraction(str(value))
    return exact if exact <= 1 else exact / 100


def meets_minimum(correct: int, total: int, minimum: Fraction) -> bool:
    """accuracy >= minimum, compared exactly (no float rounding)."""
    return total > 0 and Fraction(correct, total) >= minimum
