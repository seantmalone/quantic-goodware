"""Deterministic stand-ins for tests: a fake model and synthetic records/CSVs from the schema.

The fake model scores a row as ``Entropy / 8`` (clipped to [0, 1]), so tests control the
prediction through one column: Entropy 7.2 -> score 0.9 (malware), 1.6 -> 0.2 (goodware).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from goodware.data.schema import CLASS_NAMES, COLUMNS, FEATURE_COLUMNS, INPUT_COLUMNS, LABEL


@dataclass(frozen=True)
class FakeModelInfo:
    model_version: str = "fake-1"
    model_name: str = "fake-entropy"
    threshold: float = 0.5
    class_names: dict[int, str] = field(default_factory=lambda: dict(CLASS_NAMES))
    input_columns: list[str] = field(default_factory=lambda: list(INPUT_COLUMNS))
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))


class FakeModel:
    def __init__(self, threshold: float = 0.5, fail: bool = False):
        self.info = FakeModelInfo(threshold=threshold)
        self.fail = fail
        self.calls: list[int] = []

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.fail:
            raise RuntimeError("model exploded")
        assert list(df.columns) == list(INPUT_COLUMNS), "model must get the 27 input columns"
        self.calls.append(len(df))
        return np.clip(df["Entropy"].to_numpy(dtype=float) / 8.0, 0.0, 1.0)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.info.threshold).astype(int)


MALWARE_ENTROPY = 7.2  # score 0.9
GOODWARE_ENTROPY = 1.6  # score 0.2


def make_record(sha1: str = "a" * 40, **overrides: Any) -> dict[str, Any]:
    """One valid inline record (27 inputs, JSON types)."""
    rec: dict[str, Any] = {}
    for c in COLUMNS:
        if c.name == LABEL:
            continue
        if c.kind == "text":
            rec[c.name] = {"SHA1": sha1, "FirstSeenDate": "2015-01-01"}.get(c.name, "")
        elif c.kind == "float":
            rec[c.name] = MALWARE_ENTROPY
        else:
            rec[c.name] = 4096
    rec["ImportedDlls"] = "kernel32.dll user32.dll"
    rec.update(overrides)
    return rec


def make_rows(labels: list[int], *, flip: set[int] = frozenset()) -> list[dict[str, Any]]:
    """Rows whose prediction equals the label, except 0-based positions in ``flip``."""
    rows = []
    for i, y in enumerate(labels):
        predicted = 1 - y if i in flip else y
        entropy = MALWARE_ENTROPY if predicted == 1 else GOODWARE_ENTROPY
        row = make_record(sha1=f"{i:040x}", Entropy=entropy)
        row[LABEL] = y
        rows.append(row)
    return rows


def csv_bytes(rows: list[dict[str, Any]], *, with_label: bool = True) -> bytes:
    """CSV text for rows; drops Label when ``with_label`` is False. Values are kept as given."""
    frame = pd.DataFrame(rows)
    if not with_label and LABEL in frame:
        frame = frame.drop(columns=[LABEL])
    buf = io.StringIO()
    frame.astype(str).to_csv(buf, index=False)
    return buf.getvalue().encode()
