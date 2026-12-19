"""The production model artifact: save, load and a small prediction wrapper.

``models/production.joblib`` holds the full fitted scikit-learn pipeline (preprocessing and
model). ``models/production.json`` holds its metadata: version, SHA-256 of the joblib file,
feature schema, class mapping, threshold, library versions, dataset checksums and the git
commit of the training code. ``load_production`` checks the SHA-256 before unpickling.

Usage::

    from goodware.ml.artifact import load_production
    model = load_production()            # models/production.joblib + .json
    p = model.predict_proba(df)          # P(malware) per row, float64
    y = model.predict(df)                # 0 goodware / 1 malware at model.info.threshold

``df`` is a parsed frame as produced by ``goodware.data.schema.load_csv`` / ``parse_raw``
(int64 / float64 numerics, ``str`` text with "" for empty). Extra columns (``Label``) are
ignored; the model only ever receives ``info.input_columns``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from goodware.data.schema import BY_NAME, CLASS_NAMES, INPUT_COLUMNS, SchemaError
from goodware.data.source import ROOT

MODELS_DIR = ROOT / "models"
PRODUCTION_JOBLIB = MODELS_DIR / "production.joblib"
PRODUCTION_JSON = MODELS_DIR / "production.json"


@dataclass(frozen=True)
class ModelInfo:
    model_version: str  # e.g. "goodware-lightgbm-2026.12.18-<first 8 hex of artifact sha256>"
    model_name: str
    threshold: float  # 0.5
    class_names: dict[int, str]  # {0: "goodware", 1: "malware"}
    input_columns: list[str]  # the 27 input columns the model accepts
    feature_columns: list[str]  # the subset actually used


class ProductionModel:
    """A fitted pipeline plus its metadata."""

    def __init__(self, pipeline: Any, info: ModelInfo):
        self.pipeline = pipeline
        self.info = info
        classes = list(getattr(pipeline, "classes_", [0, 1]))
        self._pos = classes.index(1)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """P(malware) per row (an uncalibrated model score in [0, 1])."""
        missing = [c for c in self.info.input_columns if c not in df.columns]
        if missing:
            raise SchemaError([f"missing columns: {missing}"])
        X = df.loc[:, self.info.input_columns]
        return np.asarray(self.pipeline.predict_proba(X)[:, self._pos], dtype=np.float64)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """0 (goodware) / 1 (malware): malware when the score is >= ``info.threshold``."""
        return (self.predict_proba(df) >= self.info.threshold).astype(np.int64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_schema(feature_columns: list[str]) -> list[dict[str, Any]]:
    """The 27 input columns with type, role, whether empty is allowed and whether used."""
    out = []
    for name in INPUT_COLUMNS:
        col = BY_NAME[name]
        out.append(
            {
                "name": name,
                "type": {"int": "integer", "float": "number", "text": "string"}[col.kind],
                "role": col.role,
                "may_be_empty": col.may_be_empty,
                "used_by_model": name in feature_columns,
                "description": col.description,
            }
        )
    return out


def save_production(
    pipeline: Any,
    *,
    model_name: str,
    feature_columns: list[str],
    threshold: float,
    date: str,
    metadata: dict[str, Any],
    directory: Path = MODELS_DIR,
) -> ModelInfo:
    """Write ``production.joblib`` and ``production.json`` into ``directory``.

    ``date`` is ``YYYY.MM.DD``; the version string ends with the artifact's SHA-256 prefix.
    ``metadata`` is merged into the JSON (library versions, dataset checksums, commits...).
    """
    directory.mkdir(parents=True, exist_ok=True)
    joblib_path = directory / "production.joblib"
    joblib.dump(pipeline, joblib_path, compress=3)
    digest = sha256_file(joblib_path)
    info = ModelInfo(
        model_version=f"goodware-{model_name.replace('_', '-')}-{date}-{digest[:8]}",
        model_name=model_name,
        threshold=float(threshold),
        class_names=dict(CLASS_NAMES),
        input_columns=list(INPUT_COLUMNS),
        feature_columns=list(feature_columns),
    )
    doc = {
        **asdict(info),
        "class_names": {str(k): v for k, v in info.class_names.items()},
        "positive_class": 1,
        "artifact": {
            "file": joblib_path.name,
            "sha256": digest,
            "bytes": joblib_path.stat().st_size,
            "format": "joblib (compress=3) of a fitted sklearn Pipeline",
        },
        "feature_schema": feature_schema(feature_columns),
        **metadata,
    }
    (directory / "production.json").write_text(json.dumps(doc, indent=2) + "\n")
    return info


def load_production(path: Path | None = None) -> ProductionModel:
    """Load ``production.joblib`` (default ``models/``) and its ``.json`` beside it.

    Raises ``ValueError`` if the joblib file's SHA-256 differs from the one recorded.
    """
    joblib_path = Path(path) if path is not None else PRODUCTION_JOBLIB
    json_path = joblib_path.with_suffix(".json")
    doc = json.loads(json_path.read_text())
    digest = sha256_file(joblib_path)
    if digest != doc["artifact"]["sha256"]:
        raise ValueError(
            f"{joblib_path} SHA-256 {digest[:12]}... does not match {json_path.name}"
            f" ({doc['artifact']['sha256'][:12]}...)"
        )
    info = ModelInfo(
        model_version=doc["model_version"],
        model_name=doc["model_name"],
        threshold=float(doc["threshold"]),
        class_names={int(k): v for k, v in doc["class_names"].items()},
        input_columns=list(doc["input_columns"]),
        feature_columns=list(doc["feature_columns"]),
    )
    return ProductionModel(joblib.load(joblib_path), info)
