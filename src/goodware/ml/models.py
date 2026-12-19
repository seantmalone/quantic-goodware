"""Model registry: the seven models, their fixed settings and their hyperparameter search spaces.

Every model is a ``Pipeline([("features", ColumnTransformer), ("model", estimator)])``. Fixed
settings (seed, one thread per fit, quiet logging, CatBoost writing no files) are set in the
builders; the search spaces below only cover the hyperparameters being tuned. Libraries other
than scikit-learn are imported inside the builders, so importing this module stays cheap.

Search budgets (``n_iter``) were set after timing a single fit of each model on one training
fold of the chosen feature set; ``train.py`` records them with the results.

Space notation used in reports: ``loguniform(a, b)`` and ``uniform(a, b)`` are continuous on
[a, b]; ``randint(a, b)`` is an integer in [a, b) ; a list is a uniform choice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from scipy.stats import loguniform, randint, uniform
from sklearn.pipeline import Pipeline

from goodware.ml.features import SEED, build_features


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display: str
    group: str  # "baseline" (required four) or "additional"
    scaled: bool  # log + standardise numerics (linear model, MLP)
    build: Callable[[], Any]  # returns the unfitted estimator with fixed settings
    space: dict[str, Any]
    n_iter: int  # randomised-search budget; for grid search, the grid size
    search: str = "random"  # "random" or "grid"
    fixed: dict[str, Any] = field(default_factory=dict)  # recorded fixed settings
    runtime_package: str | None = None  # extra pip package needed to unpickle; None = sklearn


def _logistic():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(solver="auto", max_iter=2000, random_state=SEED)


def _tree():
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(random_state=SEED)


def _forest():
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(random_state=SEED, n_jobs=1)


def _mlp():
    from goodware.ml.mlp import TorchMLPClassifier

    return TorchMLPClassifier(random_state=SEED, n_threads=1)


def _xgboost():
    from xgboost import XGBClassifier

    return XGBClassifier(
        tree_method="hist",
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
        verbosity=0,
    )


def _lightgbm():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        objective="binary",
        subsample_freq=1,
        random_state=SEED,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
    )


def _catboost():
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        loss_function="Logloss",
        random_seed=SEED,
        thread_count=1,
        verbose=0,
        allow_writing_files=False,
    )


MODELS: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        display="Logistic Regression",
        group="baseline",
        scaled=True,
        build=_logistic,
        space={"alpha": loguniform(1e-2, 1e3), "l1_ratio": [0.0, 0.5, 1.0]},
        n_iter=20,
        fixed={"solver": "auto", "max_iter": 2000, "random_state": SEED},
    ),
    "decision_tree": ModelSpec(
        name="decision_tree",
        display="Decision Tree",
        group="baseline",
        scaled=False,
        build=_tree,
        space={
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 8, 12, 16, 24, 32],
            "min_samples_leaf": randint(1, 50),
            "max_features": [None, "sqrt", 0.3],
            "class_weight": [None, "balanced"],
        },
        n_iter=20,
        fixed={"random_state": SEED},
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        display="Random Forest",
        group="baseline",
        scaled=False,
        build=_forest,
        space={
            "n_estimators": randint(100, 401),
            "max_depth": [None, 20, 40],
            "max_features": ["sqrt", "log2", 0.02],
            "min_samples_leaf": randint(1, 6),
            "class_weight": [None, "balanced_subsample"],
        },
        n_iter=12,
        fixed={"random_state": SEED, "n_jobs": 1, "bootstrap": True},
    ),
    "mlp": ModelSpec(
        name="mlp",
        display="PyTorch MLP",
        group="baseline",
        scaled=True,
        build=_mlp,
        space={"hidden_sizes": [(128,), (256, 128), (512, 256)], "dropout": [0.1, 0.3]},
        n_iter=6,
        search="grid",
        fixed={
            "learning_rate": 1e-3,
            "weight_decay": 1e-5,
            "batch_size": 256,
            "max_epochs": 40,
            "patience": 4,
            "validation_fraction": 0.1,
            "random_state": SEED,
            "n_threads": 1,
        },
        runtime_package=None,  # inference is NumPy-only; torch is needed to train
    ),
    "xgboost": ModelSpec(
        name="xgboost",
        display="XGBoost",
        group="additional",
        scaled=False,
        build=_xgboost,
        space={
            "n_estimators": randint(200, 601),
            "learning_rate": loguniform(0.02, 0.3),
            "max_depth": randint(3, 11),
            "min_child_weight": loguniform(1.0, 20.0),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.3, 0.7),
            "reg_lambda": loguniform(0.1, 10.0),
        },
        n_iter=16,
        fixed={"tree_method": "hist", "random_state": SEED, "n_jobs": 1},
        runtime_package="xgboost",
    ),
    "lightgbm": ModelSpec(
        name="lightgbm",
        display="LightGBM",
        group="additional",
        scaled=False,
        build=_lightgbm,
        space={
            "n_estimators": randint(200, 801),
            "learning_rate": loguniform(0.02, 0.3),
            "num_leaves": randint(15, 256),
            "min_child_samples": randint(5, 101),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.3, 0.7),
            "reg_lambda": loguniform(1e-3, 10.0),
        },
        n_iter=20,
        fixed={
            "subsample_freq": 1,
            "random_state": SEED,
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": 1,
        },
        runtime_package="lightgbm",
    ),
    "catboost": ModelSpec(
        name="catboost",
        display="CatBoost",
        group="additional",
        scaled=False,
        build=_catboost,
        space={
            "iterations": randint(200, 601),
            "learning_rate": loguniform(0.03, 0.3),
            "depth": randint(4, 9),
            "l2_leaf_reg": loguniform(1.0, 10.0),
        },
        n_iter=8,
        fixed={"random_seed": SEED, "thread_count": 1, "allow_writing_files": False},
        runtime_package="catboost",
    ),
}

# Fixed settings for the feature-set exploration (fast, untuned).
EXPLORATION_MODELS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"alpha": 1.0, "l1_ratio": 0.0},
    "lightgbm": {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 63},
}


def build_pipeline(
    model: str,
    feature_set: str,
    params: dict[str, Any] | None = None,
    *,
    with_first_seen: bool = False,
    memory=None,
) -> Pipeline:
    """Unfitted pipeline for ``model`` on ``feature_set``; ``params`` are estimator params."""
    spec = MODELS[model]
    estimator = spec.build()
    if params:
        estimator.set_params(**params)
    features = build_features(feature_set, scaled=spec.scaled, with_first_seen=with_first_seen)
    return Pipeline([("features", features), ("model", estimator)], memory=memory)


def describe_space(space: dict[str, Any]) -> dict[str, str]:
    """JSON-friendly description of a search space."""
    out = {}
    for key, dist in space.items():
        if isinstance(dist, list):
            out[key] = f"choice {[list(v) if isinstance(v, tuple) else v for v in dist]}"
        else:
            name = dist.dist.name
            a, b = dist.args[:2]
            if name == "uniform":  # scipy: loc, scale
                out[key] = f"uniform({a:g}, {a + b:g})"
            elif name == "reciprocal" or name == "loguniform":
                out[key] = f"loguniform({a:g}, {b:g})"
            elif name == "randint":
                out[key] = f"randint({a}, {b})"
            else:
                out[key] = f"{name}{dist.args}"
    return out
