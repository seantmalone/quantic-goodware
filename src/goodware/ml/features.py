"""Feature pipelines.

Every learned transformation lives inside a scikit-learn ``ColumnTransformer`` so that, in
cross-validation, it is fitted on the training folds only and merely applied to the
validation fold.

Blocks:
- numeric PE-header fields: ``VarianceThreshold(0)`` drops columns that are constant on the
  training data (``Magic``, ``PE_TYPE`` and ``SizeOfOptionalHeader`` on this dataset). For the
  linear model and the MLP the values (up to ~4e9) are then put through ``sign(x)*log1p(|x|)``
  and standardised; tree models take the raw values.
- ``Identify``: one-hot; values seen fewer than ``IDENTIFY_MIN_FREQUENCY`` times in the training
  data and values never seen are pooled into one "infrequent" level; the empty string is an
  ordinary level of its own.
- ``ImportedDlls`` / ``ImportedSymbols``: TF-IDF over whitespace-separated tokens (lower-cased,
  sublinear term frequency, minimum document frequency 5, vocabulary capped at
  ``DLL_VOCAB`` / ``SYMBOL_VOCAB`` most frequent tokens).

Feature sets compared in the exploration:
- ``numeric``: the numeric block only.
- ``numeric_text``: numeric + Identify + both TF-IDF blocks (sparse).
- ``numeric_text_svd``: numeric + Identify + the two TF-IDF blocks reduced together to
  ``SVD_COMPONENTS`` dimensions by ``TruncatedSVD``.

Never used as features: ``Label`` (target), ``SHA1`` (identifier and CV group key) and
``FirstSeenDate`` (collection date; leakage). The single reported comparison run that adds
``FirstSeenDate`` uses ``with_first_seen=True``; it is never selectable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from goodware.data.schema import NUMERIC_FEATURES

SEED = 42
NUMERIC: list[str] = list(NUMERIC_FEATURES)
IDENTIFY = "Identify"
DLLS = "ImportedDlls"
SYMBOLS = "ImportedSymbols"
FIRST_SEEN = "FirstSeenDate"

DLL_VOCAB = 500
SYMBOL_VOCAB = 2000
TEXT_MIN_DF = 5
IDENTIFY_MIN_FREQUENCY = 20
SVD_COMPONENTS = 100

FEATURE_SETS: dict[str, str] = {
    "numeric": "numeric PE-header fields only (constant columns removed)",
    "numeric_text": "numeric + Identify one-hot + TF-IDF of ImportedDlls and ImportedSymbols",
    "numeric_text_svd": (
        f"numeric + Identify one-hot + the two TF-IDF blocks reduced to {SVD_COMPONENTS}"
        " dimensions by TruncatedSVD"
    ),
}
# Simplest first; used to break near-ties in the feature-set exploration.
FEATURE_SET_COMPLEXITY = ("numeric", "numeric_text_svd", "numeric_text")


def signed_log1p(x):
    """``sign(x) * log1p(|x|)``: compresses values up to ~4e9 for scale-sensitive models."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def first_seen_days(x):
    """``FirstSeenDate`` (YYYY-MM-DD) as days since 1970-01-01; unparseable -> NaN."""
    values = pd.DataFrame(x).iloc[:, 0]
    dates = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
    days = (dates - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    return days.to_numpy(dtype=np.float64).reshape(-1, 1)


def _numeric_block(scaled: bool) -> Pipeline:
    steps: list = [("variance", VarianceThreshold(0.0))]
    if scaled:
        steps += [
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    return Pipeline(steps)


def _identify_block() -> OneHotEncoder:
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=IDENTIFY_MIN_FREQUENCY,
        sparse_output=True,
        dtype=np.float32,
    )


def _tfidf(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        token_pattern=r"\S+",
        lowercase=True,
        min_df=TEXT_MIN_DF,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )


def _text_block() -> ColumnTransformer:
    return ColumnTransformer(
        [("dlls", _tfidf(DLL_VOCAB), DLLS), ("symbols", _tfidf(SYMBOL_VOCAB), SYMBOLS)]
    )


def build_features(
    feature_set: str, *, scaled: bool, with_first_seen: bool = False
) -> ColumnTransformer:
    """The fitted-on-training-data feature transformer for one feature set.

    ``scaled`` selects the log + standardise treatment of numerics (linear model, MLP).
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}; choose from {list(FEATURE_SETS)}")
    blocks: list = [("numeric", _numeric_block(scaled), NUMERIC)]
    if feature_set == "numeric_text":
        blocks += [
            ("identify", _identify_block(), [IDENTIFY]),
            ("text", _text_block(), [DLLS, SYMBOLS]),
        ]
    elif feature_set == "numeric_text_svd":
        svd_steps: list = [
            ("tfidf", _text_block()),
            ("svd", TruncatedSVD(SVD_COMPONENTS, random_state=SEED)),
        ]
        if scaled:
            svd_steps.append(("scale", StandardScaler()))
        blocks += [
            ("identify", _identify_block(), [IDENTIFY]),
            ("text", Pipeline(svd_steps), [DLLS, SYMBOLS]),
        ]
    if with_first_seen:
        first_seen: list = [("days", FunctionTransformer(first_seen_days))]
        if scaled:
            first_seen.append(("scale", StandardScaler()))
        blocks.append(("first_seen", Pipeline(first_seen), [FIRST_SEEN]))
    return ColumnTransformer(blocks, remainder="drop")


def columns_read(feature_set: str, *, with_first_seen: bool = False) -> list[str]:
    """Input columns the feature transformer reads (before the variance filter)."""
    cols = list(NUMERIC)
    if feature_set != "numeric":
        cols += [IDENTIFY, DLLS, SYMBOLS]
    if with_first_seen:
        cols.append(FIRST_SEEN)
    return cols


def used_columns(features: ColumnTransformer) -> tuple[list[str], list[str]]:
    """(columns used, numeric columns dropped by the variance filter) of a *fitted* transformer."""
    used: list[str] = []
    dropped: list[str] = []
    for name, transformer, cols in features.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        cols = [cols] if isinstance(cols, str) else list(cols)
        if name == "numeric":
            keep = transformer.named_steps["variance"].get_support()
            used += [c for c, k in zip(cols, keep, strict=True) if k]
            dropped += [c for c, k in zip(cols, keep, strict=True) if not k]
        else:
            used += cols
    return used, dropped
