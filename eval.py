"""Final evaluation: refit the frozen selection on the development set, score the hold-out once.

Refuses to run unless reports/selection.json exists (written and committed by train.py before
the hold-out is read). Then:

1. refits the frozen pipeline (feature set, hyperparameters, seed) on all of data/dev.csv;
2. scores data/holdout.csv once: AUC from P(malware), accuracy and a labeled confusion
   matrix at the frozen threshold 0.5; writes reports/holdout.json;
3. saves models/production.joblib and models/production.json, and checks that the reloaded
   artifact reproduces the in-memory predictions (on development rows).

The hold-out results are never used to change anything. If reports/holdout.json already
exists, ``--force`` is required: re-scoring is only legitimate to reproduce the committed
result (``make reproduce``), not to try another configuration.

Takes about 1-4 minutes depending on the selected model (one single-threaded fit).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

from goodware.data.schema import CLASS_NAMES, INPUT_COLUMNS, LABEL, load_csv
from goodware.data.source import CSV_SHA256, DEV_CSV, HOLDOUT_CSV, REPORTS_DIR, ZIP_SHA256
from goodware.ml.artifact import MODELS_DIR, load_production, save_production, sha256_file
from goodware.ml.features import SEED, used_columns
from goodware.ml.metrics import binary_metrics
from goodware.ml.provenance import (
    git_commit,
    git_dirty,
    jsonable,
    last_commit_touching,
    library_versions,
    machine,
    now,
)

ROOT = Path(__file__).resolve().parent
SELECTION = REPORTS_DIR / "selection.json"
HOLDOUT_REPORT = REPORTS_DIR / "holdout.json"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing reports/holdout.json (reproduction only)",
    )
    args = ap.parse_args(argv)

    if not SELECTION.exists():
        sys.exit(
            "eval.py: reports/selection.json not found. Run train.py and commit its selection"
            " before the hold-out is read."
        )
    if HOLDOUT_REPORT.exists() and not args.force:
        sys.exit(
            "eval.py: reports/holdout.json already exists, so the hold-out has been scored."
            " The hold-out is scored once and must not drive any change; rerun with --force"
            " only to reproduce the committed result with the same frozen selection."
        )

    from goodware.ml.models import build_pipeline

    selection = json.loads(SELECTION.read_text())
    model_name, feature_set = selection["model"], selection["feature_set"]
    params, threshold = selection["hyperparameters"], float(selection["threshold"])
    if "hidden_sizes" in params:  # JSON lists back to the tuple the MLP expects
        params = {**params, "hidden_sizes": tuple(params["hidden_sizes"])}
    selection_commit = last_commit_touching(SELECTION)
    print(f"selection: {model_name} on {feature_set}, {params}, threshold {threshold}")
    print(f"selection.json last committed in {selection_commit}; dirty={git_dirty(str(SELECTION))}")

    dev = load_csv(DEV_CSV)
    X_dev, y_dev = dev.loc[:, list(INPUT_COLUMNS)], dev[LABEL].to_numpy()
    pipeline = build_pipeline(model_name, feature_set, params)
    t0 = time.perf_counter()
    pipeline.fit(X_dev, y_dev)
    fit_seconds = time.perf_counter() - t0
    used, dropped = used_columns(pipeline.named_steps["features"])
    print(f"refitted on {len(dev)} development rows in {fit_seconds:.1f} s")

    # ---- the single read of the hold-out
    holdout = load_csv(HOLDOUT_CSV)
    scores = pipeline.predict_proba(holdout.loc[:, list(INPUT_COLUMNS)])[:, 1]
    metrics = binary_metrics(holdout[LABEL].to_numpy(), scores, threshold)
    scored_at = now()
    print(
        f"hold-out: AUC {metrics['auc']:.5f}, accuracy {metrics['accuracy']:.5f},"
        f" confusion matrix (rows true, columns predicted; goodware, malware)"
        f" {metrics['confusion_matrix']['matrix']}"
    )

    # ---- production artifact
    commit = git_commit()
    info = save_production(
        pipeline,
        model_name=model_name,
        feature_columns=used,
        threshold=threshold,
        date=dt.date.today().strftime("%Y.%m.%d"),
        metadata={
            "display_name": selection["display"],
            "feature_set": feature_set,
            "feature_set_description": selection["feature_set_description"],
            "dropped_by_variance_filter": dropped,
            "excluded_columns": {
                "SHA1": "identifier (row id and CV group key), not a feature",
                "FirstSeenDate": "collection date (leakage), not a feature",
                "Label": "target; never accepted as an input feature",
            },
            "hyperparameters": selection["hyperparameters"],
            "fixed_settings": selection["fixed_settings"],
            "threshold_rule": selection["threshold_rule"],
            "score_meaning": "P(malware) from the model; an uncalibrated score, not a"
            " calibrated confidence",
            "seed": SEED,
            "trained_on": {
                "file": "data/dev.csv",
                "rows": len(dev),
                "sha256": sha256_file(DEV_CSV),
                "fit_seconds": round(fit_seconds, 1),
            },
            "dataset": {
                "source": "github.com/fabriciojoc/brazilian-malware-dataset",
                "zip_sha256": ZIP_SHA256,
                "csv_sha256": CSV_SHA256,
                "holdout_sha256": sha256_file(HOLDOUT_CSV),
            },
            "training_code_commit": commit,
            "training_code_dirty": git_dirty(),
            "selection_commit": selection_commit,
            "library_versions": library_versions(),
            "machine": machine(),
            "created": now(),
            "reproduce": "make reproduce (fetch -> split -> eda -> train -> eval)",
        },
        directory=MODELS_DIR,
    )

    # The reloaded artifact must give the same scores as the in-memory pipeline.
    reloaded = load_production(MODELS_DIR / "production.joblib")
    check = X_dev.sample(n=min(2000, len(X_dev)), random_state=SEED)
    max_diff = float(
        np.max(np.abs(reloaded.predict_proba(check) - pipeline.predict_proba(check)[:, 1]))
    )
    if max_diff != 0.0:
        sys.exit(f"eval.py: reloaded artifact differs from the fitted pipeline by {max_diff}")

    report = {
        "model": model_name,
        "display": selection["display"],
        "model_version": info.model_version,
        "feature_set": feature_set,
        "hyperparameters": selection["hyperparameters"],
        "threshold": threshold,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "holdout": {
            "file": "data/holdout.csv",
            "sha256": sha256_file(HOLDOUT_CSV),
            "rows": len(holdout),
        },
        "metrics": metrics,
        "score_checksum": {
            "sum_of_scores": float(np.sum(scores)),
            "note": "sum of P(malware) over the hold-out, for artifact parity checks",
        },
        "scored_at": scored_at,
        "selection_commit": selection_commit,
        "training_code_commit": commit,
        "protocol": "The selection was frozen and committed before this script read the"
        " hold-out. The hold-out is scored once; these results are not used to change the"
        " model, features or threshold.",
        "artifact": {
            "joblib": "models/production.joblib",
            "metadata": "models/production.json",
            "sha256": json.loads((MODELS_DIR / "production.json").read_text())["artifact"][
                "sha256"
            ],
            "bytes": (MODELS_DIR / "production.joblib").stat().st_size,
            "reload_check": "reloaded artifact reproduces in-memory scores exactly on 2,000"
            " development rows",
        },
    }
    HOLDOUT_REPORT.write_text(json.dumps(jsonable(report), indent=2) + "\n")
    print(f"model version {info.model_version}")
    print(f"wrote {HOLDOUT_REPORT.relative_to(ROOT)} and models/production.{{joblib,json}}")


if __name__ == "__main__":
    main()
