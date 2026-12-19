"""The model interface the tools depend on.

The production wrapper (``goodware.ml``) satisfies this protocol structurally; the tools
never import it, so tests run against a small fake and the web layer injects the real one.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


class ModelInfoLike(Protocol):
    model_version: str
    model_name: str
    threshold: float
    class_names: dict[int, str]
    input_columns: list[str]
    feature_columns: list[str]


@runtime_checkable
class PredictiveModel(Protocol):
    info: ModelInfoLike

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(malware) per row of a parsed frame with the 27 input columns and no Label."""
        ...

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Class code (0 goodware, 1 malware) per row, using ``info.threshold``."""
        ...
