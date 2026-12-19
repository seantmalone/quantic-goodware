import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from goodware.data.schema import verify_schema
from goodware.ml.features import (
    DLL_VOCAB,
    FEATURE_SETS,
    SVD_COMPONENTS,
    SYMBOL_VOCAB,
    build_features,
    columns_read,
    first_seen_days,
    signed_log1p,
    used_columns,
)
from goodware.ml.models import build_pipeline
from ml_synthetic import split_xy, synthetic_frame

FAST = {
    "logistic_regression": {"alpha": 1.0},
    "decision_tree": {"max_depth": 6},
}


@pytest.fixture(scope="module")
def data():
    df = synthetic_frame(400, seed=1)
    verify_schema(df)
    return split_xy(df)


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
@pytest.mark.parametrize("model", list(FAST))
def test_pipeline_fits_and_predicts(data, feature_set, model):
    X, y = data
    pipe = build_pipeline(model, feature_set, FAST[model]).fit(X, y)
    p = pipe.predict_proba(X)[:, 1]
    assert p.shape == (len(X),)
    assert np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(y, p) > 0.9


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_identifier_and_date_do_not_change_predictions(data, feature_set):
    X, y = data
    pipe = build_pipeline("logistic_regression", feature_set, FAST["logistic_regression"])
    pipe.fit(X, y)
    before = pipe.predict_proba(X)[:, 1]
    changed = X.copy()
    changed["SHA1"] = ["f" * 40] * len(X)
    changed["FirstSeenDate"] = ["2100-01-01"] * len(X)
    np.testing.assert_array_equal(pipe.predict_proba(changed)[:, 1], before)
    # Refitting on the changed identifiers gives the same model too.
    refit = build_pipeline("logistic_regression", feature_set, FAST["logistic_regression"])
    np.testing.assert_allclose(refit.fit(changed, y).predict_proba(X)[:, 1], before)


def test_variance_filter_drops_constant_columns(data):
    X, y = data
    features = build_features("numeric_text", scaled=False).fit(X, y)
    used, dropped = used_columns(features)
    assert sorted(dropped) == ["Magic", "PE_TYPE", "SizeOfOptionalHeader"]
    assert not {"SHA1", "FirstSeenDate", "Label"} & set(used)
    assert {"Identify", "ImportedDlls", "ImportedSymbols"} <= set(used)
    assert set(used) | set(dropped) == set(columns_read("numeric_text"))


def test_numeric_set_ignores_text(data):
    X, y = data
    features = build_features("numeric", scaled=True).fit(X, y)
    out = features.transform(X)
    assert out.shape[1] == 22 - 3
    changed = X.assign(ImportedSymbols="", ImportedDlls="", Identify="")
    np.testing.assert_array_equal(features.transform(changed), out)


def test_text_and_svd_shapes(data):
    X, y = data
    full = build_features("numeric_text", scaled=False).fit(X, y)
    n_identify = len(full.named_transformers_["identify"].get_feature_names_out())
    n_text = len(full.named_transformers_["text"].get_feature_names_out())
    assert 2 <= n_identify <= 6 and 100 < n_text <= DLL_VOCAB + SYMBOL_VOCAB
    assert full.transform(X).shape[1] == 19 + n_identify + n_text
    svd = build_features("numeric_text_svd", scaled=True).fit(X, y).transform(X)
    assert not sp.issparse(svd) and svd.shape[1] == 19 + n_identify + SVD_COMPONENTS


def test_unseen_values_at_prediction(data):
    X, y = data
    pipe = build_pipeline("decision_tree", "numeric_text", FAST["decision_tree"]).fit(X, y)
    new = X.iloc[:3].copy()
    new["Identify"] = ["never seen packer", "", "another"]
    new["ImportedSymbols"] = ["unknownfn", "", "goodfn1 unknown"]
    assert pipe.predict_proba(new).shape == (3, 2)


def test_first_seen_feature_only_when_requested(data):
    X, y = data
    with_date = build_features("numeric", scaled=False, with_first_seen=True).fit(X, y)
    a = with_date.transform(X)
    b = with_date.transform(X.assign(FirstSeenDate="2000-01-01"))
    assert a.shape[1] == 20 and not np.array_equal(a, b)


def test_transform_helpers():
    np.testing.assert_allclose(
        signed_log1p(np.array([[0.0, np.e - 1, -(np.e - 1)]])), [[0.0, 1.0, -1.0]]
    )
    days = first_seen_days(np.array([["1970-01-02"], ["2013-01-02"], ["not a date"]]))
    assert days[0, 0] == 1.0
    assert days[1, 0] == 15707.0
    assert np.isnan(days[2, 0])
