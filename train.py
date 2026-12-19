"""Model development on the development set (data/dev.csv). The hold-out is never read here.

Steps, in order (each is cached as JSON under reports/cv/ and skipped when the file exists,
so an interrupted run resumes; ``--fresh`` recomputes everything):

1. ``feature-sets``: three feature sets (numeric, numeric_text, numeric_text_svd) x two fast
   models at fixed settings (Logistic Regression, LightGBM), 10-fold group-aware CV. The set
   with the highest mean AUC averaged over the two models is chosen; a simpler set within
   ``FEATURE_SET_MARGIN`` of the best is preferred.
2. ``search --model M`` for each of the seven models: randomised search (a fixed grid for the
   MLP) with StratifiedGroupKFold(10, shuffle=True, random_state=42), groups = SHA1; the best
   configuration by mean CV AUC is refitted on the whole development set to measure fit time,
   prediction latency, serialized size and peak memory.
3. ``first-seen``: the chosen feature set plus FirstSeenDate (days since 1970) on LightGBM
   with its tuned settings, same folds. Reported only; never selectable.
4. ``measure``: re-measure all seven refitted pipelines' latency, peak memory and cold-load
   time sequentially, so the production tie-break compares like with like.
5. ``select``: apply the selection rule (see ``select``), write reports/cv_results.json and
   reports/selection.json.

Each search runs in its own subprocess so PyTorch and the OpenMP-based boosters never share a
process (importing torch first and then fitting LightGBM/XGBoost aborts on macOS). Within a
step, ``--jobs`` (default 10) CV fits run in parallel, each single-threaded, so threads never
exceed the core count.

Run time on the development machine (Apple M1 Max, 10 cores, 32 GB): about 12 hours for a
full run: 32,200 s for the main run on 2026-12-19 (CatBoost alone 4.8 h, slowed by memory
pressure; XGBoost 1.6 h), plus 9,900 s for the Random Forest extension and ~10 minutes for
the fold analysis and measurements. Per-step times are in reports/cv_results.json ->
wall_clock. Determinism: a repeated Decision Tree search and two fits of the selected
XGBoost configuration reproduced their scores exactly; the feature-set exploration gave
identical results in two runs.

Usage::

    python train.py                       # all steps, resuming
    python train.py --fresh               # recompute all steps
    python train.py --step search --model lightgbm [--fresh]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from goodware.data.source import DEV_CSV, REPORTS_DIR
from goodware.ml.features import FEATURE_SET_COMPLEXITY, FEATURE_SETS, SEED
from goodware.ml.metrics import THRESHOLD
from goodware.ml.models import EXPLORATION_MODELS, MODELS
from goodware.ml.provenance import (
    git_commit,
    git_dirty,
    jsonable,
    library_versions,
    machine,
    now,
)

ROOT = Path(__file__).resolve().parent
CV_DIR = REPORTS_DIR / "cv"
CV_RESULTS = REPORTS_DIR / "cv_results.json"
SELECTION = REPORTS_DIR / "selection.json"
FEATURE_SET_MARGIN = 0.001  # AUC
AUC_MARGIN = 0.001  # models within this of the best mean CV AUC are near-tied
ACC_MARGIN = 0.001  # near-tied models within this of the best mean CV accuracy stay tied
RSS_MARGIN_MB = 10  # peak-memory differences below this are treated as equal
LATENCY_MARGIN = 0.10  # relative latency differences below this are treated as equal
MEMORY_LIMIT_MB = 350  # comfortable ceiling for load + predict on the 512 MB host

# Single fit on the first training fold (36,129 rows, numeric_text, one thread), measured
# 2026-12-18 before setting the budgets. Seconds for the model fit; feature fit ~3-4 s more.
# Changes to the selection procedure made after the CV results were seen and before any
# hold-out data was read, recorded so the reasoning can be audited.
RULE_REVISIONS = [
    "The production tie-break first grouped peak RSS into fixed 10 MB buckets (floor division)."
    " With LightGBM at 186.9 MB and XGBoost at 191.5 MB that put a 4.6 MB difference across a"
    " bucket edge and decided the selection on it, contrary to the documented intent that"
    " differences under 10 MB count as equal. It was changed to a margin relative to the lowest"
    " value, and a 10% relative margin was added for latency so that small timing noise cannot"
    " decide either; the artifact size remains the final criterion.",
    "Production costs were re-measured for all seven models back to back after the searches"
    " (step 'measure'), because the per-search measurements were taken under different machine"
    " conditions (heavy memory pressure during the CatBoost search).",
]
SINGLE_FIT_TIMINGS = {
    "logistic_regression": {"alpha=1, l1_ratio=0": 2.1, "alpha=1, l1_ratio=1": 15.4},
    "decision_tree": {"defaults": 17.3},
    "random_forest": {
        "300 trees, sqrt": 72.6,
        "300 trees, max_features=0.05": 147.9,
        "600 trees, max_features=0.1 (8 fits running concurrently)": 694.7,
    },
    "mlp": {"(256,128)": 8.8, "(512,256), lr 3e-4 (concurrent)": 25.5},
    "xgboost": {
        "500 trees, depth 6 (no early stopping)": 53.3,
        "early stopping, lr 0.1, depth 6 (concurrent)": 210.9,
        "early stopping, lr 0.03, depth 8 (concurrent)": 625.1,
    },
    "lightgbm": {
        "300 trees, 63 leaves (no early stopping)": 22.7,
        "early stopping, lr 0.1, 127 leaves (concurrent)": 35.3,
        "early stopping, lr 0.03, 63 leaves (concurrent)": 60.4,
    },
    "catboost": {
        "500 iterations, depth 6, no early stopping (sparse or dense input)": 205.0,
        "early stopping, lr 0.08, depth 6 (concurrent)": 539.5,
        "early stopping, lr 0.2, depth 8 (concurrent)": 596.3,
    },
}
BUDGET_NOTE = (
    "Final budgets (configurations per model): Logistic Regression 30, Decision Tree 40,"
    " Random Forest 36 (24 in the main search plus the 12-configuration extension described in"
    " random_forest_extension), PyTorch MLP 40 (full grid), XGBoost 20, LightGBM 40, CatBoost"
    " 10. Timed single fits on one training fold (see single_fit_timings_s) set them: with early"
    " stopping, XGBoost takes ~200-600 s and CatBoost ~550 s per fit single-threaded on 2.6k"
    " sparse columns, Random Forest up to ~700 s (600 trees, max_features 0.1), against ~35-60 s"
    " for LightGBM. With 10 parallel single-threaded fits the measured wall clock of this run"
    " was {total_s:,.1f} s (about {hours:.1f} hours; per step in wall_clock). The boosters use"
    " early stopping on an inner 10% split of each training fold (patience 50; at most 3,000"
    " trees for LightGBM, 2,000 for XGBoost and CatBoost) instead of searching the number of"
    " trees; the MLP stops on its own inner split (patience 5, at most 60 epochs)."
)
NONDETERMINISM_NOTE = (
    "All fits are single-threaded with fixed seeds (scikit-learn random_state, XGBoost/LightGBM"
    " random_state with LightGBM deterministic=True, CatBoost random_seed, torch.manual_seed"
    " with one thread), so repeated runs on the same machine and library versions give the same"
    " scores. Checked during development: a repeated Decision Tree search and two fits of the"
    " selected XGBoost configuration reproduced their scores exactly, and the feature-set"
    " exploration gave identical results in two runs. Other machines or library versions can"
    " differ in the last digits."
)
# History, recorded for transparency. The first run (2026-12-18, commit a738f09) used budgets
# sized for a two-hour limit: 20/20/12/6/16/20/8 configurations, tree counts searched with caps
# of 400 (RF), 600 (XGBoost, CatBoost) and 800 (LightGBM), RF max_features capped at 0.02, and a
# 6-point MLP grid. Several selected settings sat on the edge of those spaces (RF max_features
# 0.02, the smallest MLP). The project owner then lifted the time limit, so the searches were
# stopped after XGBoost (LightGBM and CatBoost had not finished) and every step was rerun with
# the larger spaces and budgets above. No hold-out data had been read. Selected results of the
# superseded first run, as finished:
SUPERSEDED_FIRST_RUN = {
    "logistic_regression": {
        "configurations": 20,
        "auc": [0.99173, 0.00362],
        "accuracy": [0.96378, 0.01117],
        "params": {"alpha": 0.1153, "l1_ratio": 0.0},
    },
    "decision_tree": {
        "configurations": 20,
        "auc": [0.9874, 0.00265],
        "accuracy": [0.94888, 0.01617],
        "params": {
            "class_weight": None,
            "criterion": "entropy",
            "max_depth": 8,
            "max_features": None,
            "min_samples_leaf": 45,
        },
    },
    "random_forest": {
        "configurations": 12,
        "auc": [0.99529, 0.00204],
        "accuracy": [0.965, 0.01263],
        "params": {
            "class_weight": None,
            "max_depth": None,
            "max_features": 0.02,
            "min_samples_leaf": 2,
            "n_estimators": 314,
        },
    },
    "mlp": {
        "configurations": 6,
        "auc": [0.99282, 0.00449],
        "accuracy": [0.96742, 0.01067],
        "params": {"dropout": 0.1, "hidden_sizes": [128]},
    },
    "xgboost": {
        "configurations": 16,
        "auc": [0.99726, 0.00126],
        "accuracy": [0.97736, 0.0103],
        "params": {
            "colsample_bytree": 0.6993,
            "learning_rate": 0.082,
            "max_depth": 8,
            "min_child_weight": 2.6501,
            "n_estimators": 407,
            "reg_lambda": 3.1235,
            "subsample": 0.8159,
        },
    },
    "lightgbm": "stopped before finishing",
    "catboost": "not started",
}


def _write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(doc), indent=2) + "\n")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def chosen_feature_set() -> str:
    return _read(CV_DIR / "feature_sets.json")["chosen"]


# ---------------------------------------------------------------- steps (run in subprocesses)


def step_feature_sets(jobs: int) -> None:
    from goodware.ml.cv import CV_DESCRIPTION, cross_validate_pipeline, load_dev
    from goodware.ml.models import build_pipeline

    t0 = time.perf_counter()
    X, y, groups = load_dev()
    results: dict[str, dict[str, Any]] = {}
    for fs in FEATURE_SETS:
        results[fs] = {}
        for model, params in EXPLORATION_MODELS.items():
            pipe = build_pipeline(model, fs, params, early_stopping=False)
            res = cross_validate_pipeline(pipe, X, y, groups, n_jobs=jobs)
            results[fs][model] = res
            print(
                f"  {fs:18s} {model:20s} AUC {res['auc']['mean']:.4f} ± {res['auc']['sd']:.4f}"
                f"  acc {res['accuracy']['mean']:.4f}  ({res['wall_clock_s']} s)",
                flush=True,
            )
    avg = {
        fs: sum(r["auc"]["mean"] for r in results[fs].values()) / len(EXPLORATION_MODELS)
        for fs in FEATURE_SETS
    }
    best = max(avg, key=avg.get)
    within = [fs for fs in FEATURE_SET_COMPLEXITY if avg[best] - avg[fs] <= FEATURE_SET_MARGIN]
    chosen = within[0]  # simplest set within the margin of the best
    per_model = {
        m: max(FEATURE_SETS, key=lambda fs, m=m: results[fs][m]["auc"]["mean"])
        for m in EXPLORATION_MODELS
    }
    reason = (
        f"'{chosen}' has the highest mean CV AUC averaged over the two exploration models"
        f" ({avg[chosen]:.4f})"
        if chosen == best
        else f"'{chosen}' is the simplest set within {FEATURE_SET_MARGIN} AUC of the best"
        f" ('{best}', {avg[best]:.4f} vs {avg[chosen]:.4f})"
    )
    reason += (
        ". Best set per model: "
        + ", ".join(f"{m} -> {fs}" for m, fs in per_model.items())
        + ". Rule: highest average of the two models' mean CV AUC; a simpler set (order"
        f" {list(FEATURE_SET_COMPLEXITY)}) within {FEATURE_SET_MARGIN} AUC of the best"
        " is preferred."
    )
    _write(
        CV_DIR / "feature_sets.json",
        {
            "cv": CV_DESCRIPTION,
            "feature_sets": FEATURE_SETS,
            "models": {
                m: {"display": MODELS[m].display, "fixed_params": p}
                for m, p in EXPLORATION_MODELS.items()
            },
            "results": results,
            "average_auc": avg,
            "chosen": chosen,
            "reason": reason,
            "wall_clock_s": round(time.perf_counter() - t0, 1),
            "finished": now(),
        },
    )
    print(f"  chosen: {chosen} — {reason}", flush=True)


def step_search(model: str, jobs: int) -> None:
    from goodware.ml.cv import load_dev, production_measurements, run_search

    t0 = time.perf_counter()
    fs = chosen_feature_set()
    X, y, groups = load_dev()
    result, best = run_search(model, fs, X, y, groups, n_jobs=jobs)
    result["production"] = production_measurements(best, X, model)
    result["wall_clock_s"] = round(time.perf_counter() - t0, 1)
    result["finished"] = now()
    _write(CV_DIR / f"{model}.json", result)
    s = result["selected"]
    print(
        f"  {model}: AUC {s['auc']['mean']:.4f} ± {s['auc']['sd']:.4f}, acc"
        f" {s['accuracy']['mean']:.4f} ± {s['accuracy']['sd']:.4f}; {s['params']}"
        f" ({result['wall_clock_s']} s)",
        flush=True,
    )


def step_first_seen(jobs: int) -> None:
    from goodware.ml.cv import CV_DESCRIPTION, cross_validate_pipeline, load_dev
    from goodware.ml.models import build_pipeline

    t0 = time.perf_counter()
    fs = chosen_feature_set()
    base = _read(CV_DIR / "lightgbm.json")
    params = base["selected"]["params"]
    X, y, groups = load_dev()
    pipe = build_pipeline("lightgbm", fs, params, with_first_seen=True)
    res = cross_validate_pipeline(pipe, X, y, groups, n_jobs=jobs)
    without = base["selected"]
    diff_auc = [a - b for a, b in zip(res["fold_auc"], without["fold_auc"], strict=True)]
    diff_acc = [a - b for a, b in zip(res["fold_accuracy"], without["fold_accuracy"], strict=True)]
    _write(
        CV_DIR / "first_seen_date.json",
        {
            "purpose": "comparison only; FirstSeenDate is excluded from every selectable model",
            "model": "lightgbm",
            "feature_set": fs,
            "params": params,
            "first_seen_encoding": "days since 1970-01-01 (unparseable -> NaN)",
            "cv": CV_DESCRIPTION + " (same folds as the LightGBM search)",
            "with_first_seen_date": res,
            "without_first_seen_date": {
                k: without[k] for k in ("fold_auc", "fold_accuracy", "auc", "accuracy")
            },
            "difference_with_minus_without": {
                "auc_mean": res["auc"]["mean"] - without["auc"]["mean"],
                "accuracy_mean": res["accuracy"]["mean"] - without["accuracy"]["mean"],
                "fold_auc": diff_auc,
                "fold_accuracy": diff_acc,
            },
            "wall_clock_s": round(time.perf_counter() - t0, 1),
            "finished": now(),
        },
    )
    print(
        f"  with FirstSeenDate: AUC {res['auc']['mean']:.4f}, acc {res['accuracy']['mean']:.4f}"
        f" (without: {without['auc']['mean']:.4f}, {without['accuracy']['mean']:.4f})",
        flush=True,
    )


def step_measure(models: list[str] | None = None, repeats: int = 3) -> None:
    """Re-measure every model's production costs together, one at a time, after all searches.

    The measurements taken at the end of each search ran while the machine was in whatever
    state that search left it (during this run: heavy memory pressure late on). Measuring all
    seven refitted pipelines back to back, sequentially, makes the tie-break comparison fair.
    Each measurement is a fresh process that imports, loads the pipeline and predicts the same
    1,000 development rows 5 times; the median over ``repeats`` processes is kept. With
    ``models``, only those entries are re-measured and the others are kept as they are.
    """
    import os
    import statistics

    from goodware.ml.cv import CACHE_DIR, bench_subprocess, load_dev

    X, _, _ = load_dev()
    path_out = CV_DIR / "production_measurements.json"
    previous = _read(path_out) if models and path_out.exists() else {}
    out: dict[str, Any] = dict(previous.get("models", {}))
    import joblib

    for m in models or list(MODELS):
        path = CACHE_DIR / "bench" / f"{m}.joblib"
        pipeline = joblib.load(path)
        runs = [bench_subprocess(pipeline, X, f"{m}_remeasure") for _ in range(repeats)]
        out[m] = {
            "latency_ms_per_1000_rows": round(
                statistics.median(r["predict_seconds_median"] for r in runs) * 1000, 1
            ),
            "peak_rss_mb_load_and_predict_1000": statistics.median(r["peak_rss_mb"] for r in runs),
            "cold_load_s": statistics.median(r["load_seconds"] for r in runs),
            "runs": runs,
        }
        print(
            f"  {m}: {out[m]['latency_ms_per_1000_rows']} ms/1k, "
            f"{out[m]['peak_rss_mb_load_and_predict_1000']} MB peak",
            flush=True,
        )
    doc = {
        "method": step_measure.__doc__,
        "load_average_at_end": os.getloadavg(),
        "measured": now(),
        "models": out,
    }
    if models:
        doc["measured_all"] = previous.get("measured_all", previous.get("measured"))
        doc["partial_updates"] = [
            *previous.get("partial_updates", []),
            {"models": models, "at": now()},
        ]
    _write(path_out, doc)


RF_EXTENSION_N_ITER = 12
RF_EXTENSION_SEED = 43
RF_EXTENSION_MAX_FEATURES = [0.05, 0.1, 0.15, 0.2, 0.3]
RF_EXTENSION_NOTE = (
    "Random Forest's selected max_features (0.1) sat on the edge of its space, so the search was"
    f" extended with {RF_EXTENSION_N_ITER} more configurations (sampler seed {RF_EXTENSION_SEED})"
    f" over max_features {RF_EXTENSION_MAX_FEATURES}, other ranges unchanged, on the same folds."
    " The reported Random Forest row is the best of all configurations by mean CV AUC. Done at"
    " the orchestrator's request after the first checkpoint, before any hold-out data was read."
)


def step_rf_extension(jobs: int) -> None:
    import dataclasses

    from goodware.ml.cv import load_dev, production_measurements, run_search

    t0 = time.perf_counter()
    fs = chosen_feature_set()
    base = MODELS["random_forest"]
    spec = dataclasses.replace(
        base,
        space={**base.space, "max_features": RF_EXTENSION_MAX_FEATURES},
        n_iter=RF_EXTENSION_N_ITER,
    )
    X, y, groups = load_dev()
    result, best = run_search(
        "random_forest", fs, X, y, groups, n_jobs=jobs, spec=spec, seed=RF_EXTENSION_SEED
    )
    original = _read(CV_DIR / "random_forest.json")
    wins = result["selected"]["auc"]["mean"] > original["selected"]["auc"]["mean"]
    # Only the overall best needs production measurements (saved as the RF bench pipeline).
    result["production"] = production_measurements(
        best, X, "random_forest" if wins else "random_forest_extension"
    )
    result["beats_original_search"] = wins
    result["note"] = RF_EXTENSION_NOTE
    result["wall_clock_s"] = round(time.perf_counter() - t0, 1)
    result["finished"] = now()
    _write(CV_DIR / "random_forest_extension.json", result)
    s = result["selected"]
    print(
        f"  random_forest extension: AUC {s['auc']['mean']:.5f} ± {s['auc']['sd']:.5f}, acc"
        f" {s['accuracy']['mean']:.5f}; {s['params']}; beats original: {wins}"
        f" ({result['wall_clock_s']} s)",
        flush=True,
    )


def merge_rf_extension(original: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    """Random Forest result over both searches: all configurations, best by mean CV AUC."""
    merged = dict(original)
    configs = [{**c, "search": "original"} for c in original["configurations"]]
    configs += [{**c, "search": "extension"} for c in ext["configurations"]]
    ranked = sorted(configs, key=lambda c: -c["auc"]["mean"])
    for rank, c in enumerate(ranked, 1):
        c["rank_by_auc"] = rank
    merged["configurations"] = configs
    if ext["beats_original_search"]:
        for key in ("selected", "fit_time_full_dev_s", "refit", "production"):
            merged[key] = ext[key]
    merged["search"] = {
        **original["search"],
        "configurations_tried": len(configs),
        "budget": original["search"]["budget"] + ext["search"]["budget"],
        "extension": {
            "note": ext["note"],
            "space": ext["search"]["space"],
            "seed": ext["search"]["seed"],
            "configurations_tried": ext["search"]["configurations_tried"],
            "wall_clock_s": ext["wall_clock_s"],
            "best_auc": ext["selected"]["auc"],
            "best_params": ext["selected"]["params"],
            "selected_from": "extension" if ext["beats_original_search"] else "original",
        },
    }
    merged["wall_clock_s"] = original["wall_clock_s"] + ext["wall_clock_s"]
    return merged


LARGE_GROUP = 10  # SHA1 groups with more than this many rows count as "large"


def step_fold_analysis(jobs: int) -> None:
    """Out-of-fold predictions of the selected configuration on the development set, to explain
    why fold accuracy varies much more than fold AUC."""
    import numpy as np
    from sklearn.model_selection import cross_val_predict

    from goodware.ml.cv import load_dev, make_cv
    from goodware.ml.models import build_pipeline

    t0 = time.perf_counter()
    sel = _read(SELECTION)
    X, y, groups = load_dev()
    pipe = build_pipeline(sel["model"], sel["feature_set"], sel["hyperparameters"])
    cv = make_cv()
    scores = cross_val_predict(
        pipe, X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=jobs
    )[:, 1]
    wrong = (scores >= THRESHOLD).astype(int) != y
    sizes = {g: n for g, n in zip(*np.unique(groups, return_counts=True), strict=True)}
    size = np.array([sizes[g] for g in groups])
    folds = []
    for k, (_, va) in enumerate(cv.split(X, y, groups)):
        g, w = groups[va], wrong[va]
        # Each SHA1 group counted once: its correctness is the mean over its rows.
        per_group = {}
        for gi, wi in zip(g, w, strict=True):
            per_group.setdefault(gi, []).append(wi)
        group_acc = 1.0 - float(np.mean([np.mean(v) for v in per_group.values()]))
        large = size[va] > LARGE_GROUP
        biggest = max(per_group, key=lambda gi: len(per_group[gi]))
        folds.append(
            {
                "fold": k,
                "rows": int(len(va)),
                "accuracy": 1.0 - float(w.mean()),
                "misclassified_rows": int(w.sum()),
                "misclassified_in_groups_over_10_rows": int((w & large).sum()),
                "rows_in_groups_over_10_rows": int(large.sum()),
                "sha1_groups": len(per_group),
                "accuracy_each_sha1_group_once": group_acc,
                "largest_group_rows": len(per_group[biggest]),
                "largest_group_misclassified_rows": int(np.sum(per_group[biggest])),
            }
        )
    acc = [f["accuracy"] for f in folds]
    gacc = [f["accuracy_each_sha1_group_once"] for f in folds]
    mis = sum(f["misclassified_rows"] for f in folds)
    mis_large = sum(f["misclassified_in_groups_over_10_rows"] for f in folds)
    doc = {
        "model": sel["model"],
        "feature_set": sel["feature_set"],
        "hyperparameters": sel["hyperparameters"],
        "method": "out-of-fold P(malware) from cross_val_predict with the same 10 folds"
        f" (development set only), threshold {THRESHOLD}; 'large' groups have more than"
        f" {LARGE_GROUP} rows with the same SHA1",
        "folds": folds,
        "row_accuracy": {
            "mean": float(np.mean(acc)),
            "sd": float(np.std(acc)),
            "min": min(acc),
            "max": max(acc),
        },
        "group_accuracy": {
            "mean": float(np.mean(gacc)),
            "sd": float(np.std(gacc)),
            "min": min(gacc),
            "max": max(gacc),
        },
        "matches_search_fold_accuracy": bool(
            np.allclose(acc, _read(CV_DIR / f"{sel['model']}.json")["selected"]["fold_accuracy"])
        ),
        "misclassified_rows": mis,
        "misclassified_rows_in_groups_over_10_rows": mis_large,
        "share_of_errors_in_groups_over_10_rows": mis_large / mis if mis else None,
        "share_of_rows_in_groups_over_10_rows": float((size > LARGE_GROUP).mean()),
        "wall_clock_s": round(time.perf_counter() - t0, 1),
        "finished": now(),
    }
    _write(CV_DIR / "fold_accuracy_analysis.json", doc)
    print(
        f"  fold accuracy {doc['row_accuracy']}, per-group {doc['group_accuracy']},"
        f" errors in large groups {mis_large}/{mis}",
        flush=True,
    )


# ---------------------------------------------------------------- selection (no heavy imports)


def select(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Selection rule, applied in order:

    1. Highest mean CV AUC. Models within ``AUC_MARGIN`` of it are near-tied.
    2. Among near-tied models: highest mean CV accuracy; those within ``ACC_MARGIN`` of it
       stay tied.
    3. Remaining ties: production considerations — models whose fresh-process peak RSS for
       load + predicting 1,000 rows exceeds ``MEMORY_LIMIT_MB`` are dropped; then lowest peak
       RSS, with models less than ``RSS_MARGIN_MB`` above the lowest counting as equal (this
       also captures dependency weight, since the library import counts); then lowest latency
       per 1,000 rows, with models within ``LATENCY_MARGIN`` (relative) of the fastest
       counting as equal; then smallest serialized artifact.
    """
    auc = {m: r["selected"]["auc"]["mean"] for m, r in results.items()}
    acc = {m: r["selected"]["accuracy"]["mean"] for m, r in results.items()}
    ranking = sorted(results, key=lambda m: -auc[m])
    best_auc = auc[ranking[0]]
    near = [m for m in ranking if best_auc - auc[m] <= AUC_MARGIN]
    reasoning = [
        f"Highest mean CV AUC: {ranking[0]} ({best_auc:.5f}). Ranking by mean CV AUC: "
        + ", ".join(f"{m} {auc[m]:.5f}" for m in ranking)
        + "."
    ]
    decided_by = "auc"
    near_acc = [ranking[0]]
    if len(near) == 1:
        reasoning.append(
            f"No other model is within {AUC_MARGIN} AUC (runner-up {ranking[1]} is"
            f" {best_auc - auc[ranking[1]]:.5f} behind), so {near[0]} is selected on AUC alone."
        )
        chosen = near[0]
    else:
        reasoning.append(
            f"Within {AUC_MARGIN} AUC of the best (near-tied): {near}. Tie-break 1: mean CV"
            " accuracy: " + ", ".join(f"{m} {acc[m]:.5f}" for m in near) + "."
        )
        best_acc = max(acc[m] for m in near)
        near_acc = [m for m in near if best_acc - acc[m] <= ACC_MARGIN]
        if len(near_acc) == 1:
            chosen, decided_by = near_acc[0], "accuracy"
            reasoning.append(
                f"{chosen} has the highest accuracy and no near-tied model is within"
                f" {ACC_MARGIN} of it, so it is selected."
            )
        else:
            decided_by = "production"
            prod = {m: results[m]["production"] for m in near_acc}
            fits = [
                m
                for m in near_acc
                if prod[m]["peak_rss_mb_load_and_predict_1000"] < MEMORY_LIMIT_MB
            ]
            pool = fits or near_acc

            rss = {m: prod[m]["peak_rss_mb_load_and_predict_1000"] for m in pool}
            pool = [m for m in pool if rss[m] - min(rss.values()) < RSS_MARGIN_MB]
            lat = {m: prod[m]["latency_ms_per_1000_rows"] for m in pool}
            pool = [m for m in pool if lat[m] <= min(lat.values()) * (1 + LATENCY_MARGIN)]
            chosen = min(pool, key=lambda m: prod[m]["serialized_bytes"])
            reasoning.append(
                f"Still tied within {ACC_MARGIN} accuracy: {near_acc}. Tie-break 2: production"
                f" considerations on a 512 MB host (peak RSS < {MEMORY_LIMIT_MB} MB required;"
                f" then lowest peak RSS, differences under {RSS_MARGIN_MB} MB counting as equal;"
                f" then lowest latency, differences under {LATENCY_MARGIN:.0%} counting as equal;"
                " then smallest artifact): "
                + "; ".join(
                    f"{m}: {prod[m]['peak_rss_mb_load_and_predict_1000']} MB peak,"
                    f" {prod[m]['latency_ms_per_1000_rows']} ms/1k rows,"
                    f" {prod[m]['serialized_bytes'] / 1e6:.2f} MB"
                    for m in near_acc
                )
                + f". Selected: {chosen}."
            )
    return {
        "model": chosen,
        "decided_by": decided_by,
        "near_tied": near,
        "tied_after_accuracy": near_acc if decided_by == "production" else [chosen],
        "reasoning": reasoning,
    }


def step_select() -> None:
    fs_doc = _read(CV_DIR / "feature_sets.json")
    results = {m: _read(CV_DIR / f"{m}.json") for m in MODELS}
    rf_ext_path = CV_DIR / "random_forest_extension.json"
    if rf_ext_path.exists():
        results["random_forest"] = merge_rf_extension(results["random_forest"], _read(rf_ext_path))
    first_seen = _read(CV_DIR / "first_seen_date.json")
    fold_path = CV_DIR / "fold_accuracy_analysis.json"
    fold_analysis = _read(fold_path) if fold_path.exists() else None
    remeasured = CV_DIR / "production_measurements.json"
    if remeasured.exists():  # fair, sequential re-measurement replaces the per-search figures
        prod = _read(remeasured)
        for m in MODELS:
            p = results[m]["production"]
            p["at_end_of_search"] = {
                k: p[k]
                for k in (
                    "latency_ms_per_1000_rows",
                    "peak_rss_mb_load_and_predict_1000",
                    "cold_load_s",
                )
            }
            for k in (
                "latency_ms_per_1000_rows",
                "peak_rss_mb_load_and_predict_1000",
                "cold_load_s",
            ):
                p[k] = prod["models"][m][k]
            p["measured"] = (
                "re-measured for all models sequentially after the searches (median of 3 fresh"
                " processes, each predicting 1,000 development rows 5 times, single thread);"
                " joblib compress=3 size of the pipeline refitted on the whole development set"
            )
    decision = select(results)
    chosen = decision["model"]
    r = results[chosen]
    if decision["decided_by"] == "production":
        others = [m for m in decision["near_tied"] if m != chosen]
        tied = [m for m in others if m in decision.get("tied_after_accuracy", [])]
        decision["reasoning"].append(
            f"{chosen} and {', '.join(tied)} are statistically indistinguishable on"
            " cross-validation: their mean AUC and accuracy differ by far less than one"
            " fold-to-fold SD, so the choice between them rests on the production criteria,"
            " not on predictive performance. The production tie-break rule was revised (see"
            " rule_revisions) after the CV results were seen and before any hold-out data was"
            " read; data/holdout.csv had not been opened when this selection was frozen."
        )
    if fold_analysis is not None and fold_analysis["model"] != chosen:
        fold_analysis = None  # analysis of a model that is no longer selected; rerun it
    spec = MODELS[chosen]
    commit, dirty = git_commit(), git_dirty()

    from goodware.data.source import CSV_SHA256
    from goodware.ml.artifact import sha256_file

    table = [
        {
            "model": m,
            "display": results[m]["display"],
            "group": results[m]["group"],
            "configurations_tried": results[m]["search"]["configurations_tried"],
            "auc_mean": results[m]["selected"]["auc"]["mean"],
            "auc_sd": results[m]["selected"]["auc"]["sd"],
            "accuracy_mean": results[m]["selected"]["accuracy"]["mean"],
            "accuracy_sd": results[m]["selected"]["accuracy"]["sd"],
            "fit_time_full_dev_s": results[m]["fit_time_full_dev_s"],
            "latency_ms_per_1000_rows": results[m]["production"]["latency_ms_per_1000_rows"],
            "serialized_bytes": results[m]["production"]["serialized_bytes"],
            "peak_rss_mb": results[m]["production"]["peak_rss_mb_load_and_predict_1000"],
            "search_wall_clock_s": results[m]["wall_clock_s"],
        }
        for m in sorted(results, key=lambda m: -results[m]["selected"]["auc"]["mean"])
    ]
    wall = {
        "feature_sets_s": fs_doc["wall_clock_s"],
        **{f"search_{m}_s": results[m]["wall_clock_s"] for m in MODELS},
        "first_seen_date_s": first_seen["wall_clock_s"],
    }
    wall["total_s"] = round(sum(wall.values()), 1)
    selection = {
        "model": chosen,
        "display": spec.display,
        "feature_set": r["feature_set"],
        "feature_set_description": FEATURE_SETS[r["feature_set"]],
        "hyperparameters": r["selected"]["params"],
        "fixed_settings": spec.fixed,
        "threshold": THRESHOLD,
        "threshold_rule": "predict malware (1) when P(malware) >= threshold; frozen, not tuned",
        "class_names": {"0": "goodware", "1": "malware"},
        "cv": {
            "auc": r["selected"]["auc"],
            "accuracy": r["selected"]["accuracy"],
        },
        "rule": select.__doc__,
        "margins": {
            "auc": AUC_MARGIN,
            "accuracy": ACC_MARGIN,
            "rss_margin_mb": RSS_MARGIN_MB,
            "latency_margin_relative": LATENCY_MARGIN,
            "memory_limit_mb": MEMORY_LIMIT_MB,
        },
        "rule_revisions": RULE_REVISIONS,
        "decided_by": decision["decided_by"],
        "near_tied": decision["near_tied"],
        "tied_after_accuracy": decision["tied_after_accuracy"],
        "reasoning": decision["reasoning"],
        "excluded_features": ["Label", "SHA1", "FirstSeenDate"],
        "seed": SEED,
        "selected_at": now(),
        "git_commit": commit,
        "git_dirty": dirty,
        "frozen": "Preprocessing, hyperparameters and threshold are frozen here, before"
        " data/holdout.csv is read. eval.py refits this configuration on the whole development"
        " set and scores the hold-out once.",
    }
    cv_results = {
        "generated": now(),
        "git_commit": commit,
        "git_dirty": dirty,
        "protocol": {
            "data": {
                "file": "data/dev.csv",
                "sha256": sha256_file(DEV_CSV),
                "source_csv_sha256": CSV_SHA256,
                "note": "development set only (80%); the hold-out is not read by train.py",
            },
            "cv": fs_doc["cv"],
            "scoring": {
                "auc": "ROC AUC from predict_proba[:, 1] (malware-class probability)",
                "accuracy": f"accuracy of (P(malware) >= {THRESHOLD})",
                "primary": "auc",
            },
            "sd": "population SD over the 10 folds (ddof=0, as scikit-learn's std_test_score)",
            "seed": SEED,
            "excluded_features": ["Label", "SHA1", "FirstSeenDate"],
            "budgets": {m: results[m]["search"]["budget"] for m in MODELS},
            "budget_note": BUDGET_NOTE.format(
                total_s=wall["total_s"], hours=wall["total_s"] / 3600
            ),
            "random_forest_extension": RF_EXTENSION_NOTE if rf_ext_path.exists() else None,
            "superseded_first_run": {
                "note": "first run under a two-hour limit; stopped and rerun with larger"
                " budgets before any hold-out data was read (pairs are mean, SD)",
                "results": SUPERSEDED_FIRST_RUN,
            },
            "single_fit_timings_s": SINGLE_FIT_TIMINGS,
            "nondeterminism": NONDETERMINISM_NOTE,
            "machine": machine(),
            "library_versions": library_versions(),
        },
        "feature_set_exploration": fs_doc,
        "table": table,
        "models": results,
        "first_seen_date_comparison": first_seen,
        "fold_accuracy_analysis": fold_analysis,
        "selection": selection,
        "wall_clock": wall,
    }
    _write(CV_RESULTS, cv_results)
    _write(SELECTION, selection)
    print("\n".join(decision["reasoning"]), flush=True)
    print(f"wrote {CV_RESULTS.relative_to(ROOT)} and {SELECTION.relative_to(ROOT)}", flush=True)


# ---------------------------------------------------------------- orchestration


def _child(args: list[str]) -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    print(f"$ {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--step",
        choices=[
            "feature-sets",
            "search",
            "rf-extension",
            "first-seen",
            "measure",
            "select",
            "fold-analysis",
        ],
    )
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--jobs", type=int, default=10, help="parallel CV fits (1 thread each)")
    ap.add_argument("--fresh", action="store_true", help="recompute cached steps")
    args = ap.parse_args()

    if args.step == "feature-sets":
        return step_feature_sets(args.jobs)
    if args.step == "search":
        if not args.model:
            ap.error("--step search needs --model")
        return step_search(args.model, args.jobs)
    if args.step == "first-seen":
        return step_first_seen(args.jobs)
    if args.step == "rf-extension":
        return step_rf_extension(args.jobs)
    if args.step == "fold-analysis":
        return step_fold_analysis(args.jobs)
    if args.step == "measure":
        return step_measure([args.model] if args.model else None)
    if args.step == "select":
        return step_select()

    t0 = time.perf_counter()
    jobs = ["--jobs", str(args.jobs)]
    plan = [(CV_DIR / "feature_sets.json", ["--step", "feature-sets", *jobs])]
    plan += [(CV_DIR / f"{m}.json", ["--step", "search", "--model", m, *jobs]) for m in MODELS]
    plan.append((CV_DIR / "random_forest_extension.json", ["--step", "rf-extension", *jobs]))
    plan.append((CV_DIR / "first_seen_date.json", ["--step", "first-seen", *jobs]))
    plan.append((CV_DIR / "production_measurements.json", ["--step", "measure"]))
    for output, child_args in plan:
        if output.exists() and not args.fresh:
            print(f"skip {output.relative_to(ROOT)} (exists; --fresh recomputes)", flush=True)
            continue
        _child(child_args)
    step_select()
    # Explain the fold-to-fold accuracy spread of the selected configuration, then reassemble.
    fold_path = CV_DIR / "fold_accuracy_analysis.json"
    if (
        args.fresh
        or not fold_path.exists()
        or _read(fold_path)["model"] != _read(SELECTION)["model"]
    ):
        _child(["--step", "fold-analysis", *jobs])
    step_select()
    print(f"train.py finished in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
