"""Model registry: the seven models, their fixed settings and their hyperparameter search spaces.

Every model is a ``Pipeline([("features", ColumnTransformer), ("model", estimator)])``. Fixed
settings (seed, one thread per fit, quiet logging, CatBoost writing no files) are set in the
builders; the search spaces below only cover the hyperparameters being tuned. Libraries other
than scikit-learn are imported inside the builders, so importing this module stays cheap.

Search budgets (``n_iter``) were first set from a timed single fit per model under a two-hour
limit; that limit was lifted and the budgets enlarged before any hold-out data was read (see
``train.py`` BUDGET_NOTE). The boosters use early stopping on an inner split of the training
fold instead of searching the number of trees.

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
    wrap: Callable[[Any], Any] | None = None  # early-stopping wrapper (boosters)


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


# Early stopping for the boosters: up to MAX_ROUNDS trees, stop after STOPPING_ROUNDS rounds
# without improvement of the inner-validation log loss (10% of the training data, see
# goodware.ml.early_stopping). The number of trees is therefore not searched.
MAX_ROUNDS = {"xgboost": 2000, "lightgbm": 3000, "catboost": 2000}
STOPPING_ROUNDS = 50
INNER_VALIDATION_FRACTION = 0.1


def _early_stopping(library: str):
    def wrap(estimator):
        from goodware.ml.early_stopping import EarlyStoppingBooster

        return EarlyStoppingBooster(
            estimator,
            library=library,
            max_rounds=MAX_ROUNDS[library],
            stopping_rounds=STOPPING_ROUNDS,
            validation_fraction=INNER_VALIDATION_FRACTION,
            random_state=SEED,
        )

    return wrap


def _early_stopping_fixed(library: str) -> dict[str, Any]:
    return {
        "early_stopping": f"inner split {INNER_VALIDATION_FRACTION:.0%} of the training data"
        " (stratified, identical feature rows kept together), patience"
        f" {STOPPING_ROUNDS} rounds on log loss, at most {MAX_ROUNDS[library]} trees",
    }


MODELS: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        display="Logistic Regression",
        group="baseline",
        scaled=True,
        build=_logistic,
        space={"alpha": loguniform(1e-3, 1e3), "l1_ratio": [0.0, 0.5, 1.0]},
        n_iter=30,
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
            "max_depth": [None, 6, 8, 10, 12, 16, 24, 32],
            "min_samples_leaf": randint(1, 101),
            "max_features": [None, "sqrt", 0.1, 0.3],
            "class_weight": [None, "balanced"],
            "ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3],
        },
        n_iter=40,
        fixed={"random_state": SEED},
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        display="Random Forest",
        group="baseline",
        scaled=False,
        build=_forest,
        space={
            "n_estimators": randint(100, 501),
            "max_depth": [None, 20, 40],
            "max_features": ["sqrt", "log2", 0.02, 0.05, 0.1],
            "min_samples_leaf": randint(1, 6),
            "class_weight": [None, "balanced_subsample"],
        },
        n_iter=24,
        fixed={"random_state": SEED, "n_jobs": 1, "bootstrap": True},
    ),
    "mlp": ModelSpec(
        name="mlp",
        display="PyTorch MLP",
        group="baseline",
        scaled=True,
        build=_mlp,
        space={
            "hidden_sizes": [(64,), (128,), (256,), (256, 128), (512, 256)],
            "dropout": [0.1, 0.3],
            "learning_rate": [1e-3, 3e-4],
            "weight_decay": [0.0, 1e-4],
        },
        n_iter=40,
        search="grid",
        fixed={
            "batch_size": 256,
            "max_epochs": 60,
            "patience": 5,
            "validation_fraction": 0.1,
            "early_stopping": "inner split 10% of the training data (stratified, identical"
            " feature rows kept together), patience 5 epochs on log loss, best epoch restored",
            "optimizer": "Adam",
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
        wrap=_early_stopping("xgboost"),
        space={
            "learning_rate": loguniform(0.03, 0.3),
            "max_depth": randint(3, 11),
            "min_child_weight": loguniform(0.5, 20.0),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.2, 0.8),
            "reg_lambda": loguniform(0.1, 20.0),
            "gamma": [0.0, 0.1, 1.0],
        },
        n_iter=20,
        fixed={
            "tree_method": "hist",
            "random_state": SEED,
            "n_jobs": 1,
            **_early_stopping_fixed("xgboost"),
        },
        runtime_package="xgboost",
    ),
    "lightgbm": ModelSpec(
        name="lightgbm",
        display="LightGBM",
        group="additional",
        scaled=False,
        build=_lightgbm,
        wrap=_early_stopping("lightgbm"),
        space={
            "learning_rate": loguniform(0.01, 0.3),
            "num_leaves": randint(15, 256),
            "min_child_samples": randint(5, 101),
            "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.2, 0.8),
            "reg_lambda": loguniform(1e-3, 20.0),
        },
        n_iter=40,
        fixed={
            "subsample_freq": 1,
            "random_state": SEED,
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": 1,
            **_early_stopping_fixed("lightgbm"),
        },
        runtime_package="lightgbm",
    ),
    "catboost": ModelSpec(
        name="catboost",
        display="CatBoost",
        group="additional",
        scaled=False,
        build=_catboost,
        wrap=_early_stopping("catboost"),
        space={
            "learning_rate": loguniform(0.08, 0.3),
            "depth": randint(4, 9),
            "l2_leaf_reg": loguniform(1.0, 10.0),
        },
        n_iter=10,
        fixed={
            "random_seed": SEED,
            "thread_count": 1,
            "allow_writing_files": False,
            **_early_stopping_fixed("catboost"),
        },
        runtime_package="catboost",
    ),
}

# Fixed settings for the feature-set exploration (fast, untuned, no early stopping).
EXPLORATION_MODELS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"alpha": 1.0, "l1_ratio": 0.0},
    "lightgbm": {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 63},
}


def param_path(model: str, name: str) -> str:
    """Where a searched hyperparameter lives on the pipeline's ``model`` step."""
    return f"estimator__{name}" if MODELS[model].wrap is not None else name


def build_pipeline(
    model: str,
    feature_set: str,
    params: dict[str, Any] | None = None,
    *,
    with_first_seen: bool = False,
    early_stopping: bool = True,
    memory=None,
) -> Pipeline:
    """Unfitted pipeline for ``model`` on ``feature_set``.

    ``params`` are the wrapped estimator's hyperparameters (as in the search spaces). With
    ``early_stopping=False`` the boosters are built without the early-stopping wrapper (used
    only by the fixed-settings feature-set exploration).
    """
    spec = MODELS[model]
    estimator = spec.build()
    if params:
        estimator.set_params(**params)
    if early_stopping and spec.wrap is not None:
        estimator = spec.wrap(estimator)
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
