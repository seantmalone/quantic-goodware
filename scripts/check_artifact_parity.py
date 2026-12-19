"""Portability check of the committed production artifact.

In a ``python:3.12-slim`` linux/amd64 container with only ``requirements.txt`` and this
package installed, load ``models/production.joblib`` and score ``data/holdout.csv``; compare
with ``reports/holdout.json``: AUC within 1e-6, accuracy within 1e-12 and the confusion matrix
exactly. Also records the cold load time and the peak resident memory of (a) importing and
loading the artifact and (b) additionally predicting the ~10,000 hold-out rows, since the
deployed host has 512 MB of RAM.

Writes reports/parity.json and exits non-zero on a mismatch. Needs Docker; on Apple silicon
the amd64 container runs under emulation (Rosetta), which slows it down but does not change
the arithmetic. The hold-out is read only after eval.py has scored it, to check the artifact,
never to change it.

    python scripts/check_artifact_parity.py            # build + run in Docker (host side)
    python scripts/check_artifact_parity.py --inside   # what runs inside the container
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "python:3.12-slim"
PLATFORM = "linux/amd64"
AUC_TOLERANCE = 1e-6


def peak_rss_mb() -> float:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def inside(repo: Path) -> dict:
    """Runs in the container (or locally): load, score, compare, measure."""
    import platform

    t0 = time.perf_counter()
    from goodware.data.schema import INPUT_COLUMNS, LABEL, load_csv
    from goodware.ml.artifact import load_production
    from goodware.ml.metrics import binary_metrics

    import_s = time.perf_counter() - t0
    rss_imports = peak_rss_mb()

    t1 = time.perf_counter()
    model = load_production(repo / "models" / "production.joblib")
    load_s = time.perf_counter() - t1
    rss_loaded = peak_rss_mb()

    holdout = load_csv(repo / "data" / "holdout.csv")
    X = holdout.loc[:, list(INPUT_COLUMNS)]
    rss_data = peak_rss_mb()
    t2 = time.perf_counter()
    scores = model.predict_proba(X)
    predict_s = time.perf_counter() - t2
    rss_predicted = peak_rss_mb()
    metrics = binary_metrics(holdout[LABEL].to_numpy(), scores, model.info.threshold)

    expected = json.loads((repo / "reports" / "holdout.json").read_text())
    exp = expected["metrics"]
    auc_diff = abs(metrics["auc"] - exp["auc"])
    acc_diff = abs(metrics["accuracy"] - exp["accuracy"])
    cm_equal = metrics["confusion_matrix"]["matrix"] == exp["confusion_matrix"]["matrix"]
    sum_diff = abs(float(scores.sum()) - expected["score_checksum"]["sum_of_scores"])
    ok = auc_diff <= AUC_TOLERANCE and acc_diff <= 1e-12 and cm_equal
    import importlib.metadata as md

    return {
        "ok": ok,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "model_version": model.info.model_version,
        "rows_scored": len(X),
        "auc": metrics["auc"],
        "expected_auc": exp["auc"],
        "auc_abs_diff": auc_diff,
        "auc_tolerance": AUC_TOLERANCE,
        "accuracy": metrics["accuracy"],
        "expected_accuracy": exp["accuracy"],
        "confusion_matrix": metrics["confusion_matrix"],
        "confusion_matrix_equal": cm_equal,
        "sum_of_scores_abs_diff": sum_diff,
        "timings_s": {
            "import": round(import_s, 2),
            "load_artifact": round(load_s, 2),
            "predict_holdout": round(predict_s, 2),
        },
        "peak_rss_mb": {
            "after_imports": round(rss_imports, 1),
            "after_loading_artifact": round(rss_loaded, 1),
            "after_parsing_holdout_csv": round(rss_data, 1),
            "after_predicting_holdout": round(rss_predicted, 1),
        },
        "library_versions": {
            name: md.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")
            + tuple(n for n in ("lightgbm", "xgboost", "xgboost-cpu", "catboost") if _installed(n))
        },
        "torch_installed": _installed("torch"),
    }


def _installed(name: str) -> bool:
    import importlib.metadata as md

    try:
        md.version(name)
    except md.PackageNotFoundError:
        return False
    return True


def run_docker() -> dict:
    script = (
        "set -e; mkdir -p /app; cp -r /repo/pyproject.toml /repo/README.md /repo/src /app/;"
        " pip install --quiet --no-cache-dir --root-user-action=ignore -r /repo/requirements.txt;"
        " pip install --quiet --no-cache-dir --root-user-action=ignore --no-deps /app;"
        " cd /tmp && python /repo/scripts/check_artifact_parity.py --inside --repo /repo"
    )
    cmd = [
        "docker", "run", "--rm", "--platform", PLATFORM,
        "-v", f"{ROOT}:/repo:ro", IMAGE, "bash", "-c", script,
    ]  # fmt: skip
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        sys.exit(f"docker run failed with exit code {res.returncode}")
    out = json.loads(res.stdout.strip().splitlines()[-1])
    out["container"] = {
        "image": IMAGE,
        "platform": PLATFORM,
        "wall_clock_s": round(time.perf_counter() - t0, 1),
    }
    out["installed"] = "requirements.txt + this package (pip install --no-deps); nothing else"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inside", action="store_true", help="run the check in this interpreter")
    ap.add_argument("--repo", type=Path, default=ROOT)
    args = ap.parse_args()
    if args.inside:
        print(json.dumps(inside(args.repo)))
        return
    result = run_docker()
    (ROOT / "reports" / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        sys.exit("artifact parity check FAILED")


if __name__ == "__main__":
    main()
