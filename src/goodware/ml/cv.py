"""Cross-validation, hyperparameter search and production measurements on the development set.

Protocol: ``StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`` on
``data/dev.csv`` with groups = ``SHA1``. Both scorers read the malware-class probability:
AUC directly, accuracy after thresholding at 0.5. Mean ± SD over the 10 folds uses the
population SD (ddof=0), as scikit-learn's ``std_test_score`` does.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_validate,
)

from goodware.data.schema import GROUP_KEY, INPUT_COLUMNS, LABEL, load_csv
from goodware.data.source import DEV_CSV, ROOT
from goodware.ml.features import SEED
from goodware.ml.metrics import SCORERS, mean_sd
from goodware.ml.models import MODELS, ModelSpec, build_pipeline, describe_space, param_path
from goodware.ml.provenance import jsonable

N_SPLITS = 10
CV_DESCRIPTION = (
    f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) on the"
    " development set (data/dev.csv), groups = SHA1"
)
SD_CONVENTION = "population SD over the 10 folds (ddof=0, as scikit-learn's std_test_score)"
CACHE_DIR = Path(os.environ.get("GOODWARE_CACHE", ROOT / ".cache" / "goodware"))
LATENCY_ROWS = 1000


def make_cv() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def load_dev() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(X with the 27 input columns, y, groups) from the development set only."""
    df = load_csv(DEV_CSV)
    return df.loc[:, list(INPUT_COLUMNS)], df[LABEL].to_numpy(), df[GROUP_KEY].to_numpy()


def fold_summary(auc: list[float], acc: list[float]) -> dict[str, Any]:
    return {
        "fold_auc": [float(v) for v in auc],
        "fold_accuracy": [float(v) for v in acc],
        "auc": mean_sd(auc),
        "accuracy": mean_sd(acc),
    }


def cross_validate_pipeline(pipeline, X, y, groups, *, n_jobs: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = cross_validate(
        pipeline,
        X,
        y,
        groups=groups,
        cv=make_cv(),
        scoring=SCORERS,
        n_jobs=n_jobs,
        error_score="raise",
    )
    out = fold_summary(list(res["test_auc"]), list(res["test_accuracy"]))
    out["mean_fit_time_s"] = float(np.mean(res["fit_time"]))
    out["wall_clock_s"] = round(time.perf_counter() - t0, 1)
    return out


def run_search(
    model: str,
    feature_set: str,
    X,
    y,
    groups,
    *,
    n_jobs: int,
    spec: ModelSpec | None = None,
    seed: int = SEED,
) -> tuple[dict[str, Any], Any]:
    """Randomised (grid for the MLP) search; best configuration by mean CV AUC, refitted on
    the whole development set to measure fit time, latency and size.

    ``spec`` overrides the registry entry (used to extend a search with another space and
    budget); ``seed`` is the sampler seed of the randomised search."""
    spec = spec or MODELS[model]
    memory = joblib.Memory(CACHE_DIR / "pipeline_cache", verbose=0)
    pipe = build_pipeline(model, feature_set, memory=memory)
    grid = {f"model__{param_path(model, k)}": v for k, v in spec.space.items()}
    prefix = "model__" + param_path(model, "")
    common = dict(
        scoring=SCORERS,
        refit="auc",
        cv=make_cv(),
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )
    if spec.search == "grid":
        search = GridSearchCV(pipe, grid, **common)
    else:
        search = RandomizedSearchCV(pipe, grid, n_iter=spec.n_iter, random_state=seed, **common)
    t0 = time.perf_counter()
    search.fit(X, y, groups=groups)
    wall = time.perf_counter() - t0

    r = search.cv_results_
    n_configs = len(r["params"])
    configs = []
    for i in range(n_configs):
        configs.append(
            {
                "params": {k.removeprefix(prefix): v for k, v in r["params"][i].items()},
                "auc": {"mean": r["mean_test_auc"][i], "sd": r["std_test_auc"][i]},
                "accuracy": {"mean": r["mean_test_accuracy"][i], "sd": r["std_test_accuracy"][i]},
                "mean_fit_time_s": r["mean_fit_time"][i],
                "rank_by_auc": r["rank_test_auc"][i],
            }
        )
    b = search.best_index_
    fold_auc = [r[f"split{k}_test_auc"][b] for k in range(N_SPLITS)]
    fold_acc = [r[f"split{k}_test_accuracy"][b] for k in range(N_SPLITS)]
    best = search.best_estimator_
    best.set_params(memory=None)
    refit_info: dict[str, Any] = {}
    if hasattr(best.named_steps["model"], "best_iteration_"):
        refit_info["best_iteration_full_dev_refit"] = best.named_steps["model"].best_iteration_
    if hasattr(best.named_steps["model"], "n_epochs_"):
        refit_info["epochs_full_dev_refit"] = best.named_steps["model"].n_epochs_
        refit_info["best_epoch_full_dev_refit"] = best.named_steps["model"].best_epoch_

    selected = {
        "params": configs[b]["params"],
        **fold_summary(fold_auc, fold_acc),
        "cv_mean_fit_time_s": float(r["mean_fit_time"][b]),
        "cv_mean_score_time_s": float(r["mean_score_time"][b]),
    }
    return jsonable(
        {
            "model": model,
            "display": spec.display,
            "group": spec.group,
            "feature_set": feature_set,
            "search": {
                "strategy": "grid" if spec.search == "grid" else "randomised",
                "configurations_tried": n_configs,
                "budget": spec.n_iter,
                "space": describe_space(spec.space),
                "fixed_settings": spec.fixed,
                "seed": seed,
                "cv": CV_DESCRIPTION,
                "selection": "highest mean CV AUC (refit='auc')",
                "parallel_workers": n_jobs,
                "threads_per_fit": 1,
                "wall_clock_s": round(wall, 1),
            },
            "configurations": configs,
            "selected": selected,
            "fit_time_full_dev_s": round(float(search.refit_time_), 2),
            "refit": refit_info,
        }
    ), best


def serialized_size(pipeline) -> int:
    buf = io.BytesIO()
    joblib.dump(pipeline, buf, compress=3)
    return buf.getbuffer().nbytes


def latency_ms_per_1000(pipeline, X: pd.DataFrame, repeat: int = 5) -> float:
    sample = X.sample(n=LATENCY_ROWS, random_state=SEED)
    pipeline.predict_proba(sample.iloc[:10])  # warm-up
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        pipeline.predict_proba(sample)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000.0)


def bench_subprocess(pipeline, X: pd.DataFrame, name: str) -> dict[str, Any]:
    """Peak RSS and cold-load time in a fresh interpreter (load + predict 1,000 rows)."""
    out_dir = CACHE_DIR / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{name}.joblib"
    rows_path = out_dir / "rows_1000.pkl"
    joblib.dump(pipeline, model_path, compress=3)
    X.sample(n=LATENCY_ROWS, random_state=SEED).to_pickle(rows_path)
    res = subprocess.run(
        [sys.executable, "-m", "goodware.ml.bench", str(model_path), str(rows_path)],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def production_measurements(pipeline, X: pd.DataFrame, name: str) -> dict[str, Any]:
    bench = bench_subprocess(pipeline, X, name)
    return {
        "latency_ms_per_1000_rows": round(latency_ms_per_1000(pipeline, X), 1),
        "serialized_bytes": serialized_size(pipeline),
        "cold_load_s": bench["load_seconds"],
        "peak_rss_mb_load_and_predict_1000": bench["peak_rss_mb"],
        "measured": "single thread; model refitted on the whole development set; joblib"
        " compress=3; peak RSS of a fresh process that imports, loads and predicts 1,000 rows",
    }
