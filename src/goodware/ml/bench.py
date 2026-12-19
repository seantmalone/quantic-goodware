"""Measure cold load time, prediction time and peak memory of a pickled pipeline.

Run in a fresh process so the peak resident set size reflects only: the Python interpreter,
the imports needed to load the pipeline, the pipeline itself, the input rows and prediction::

    python -m goodware.ml.bench MODEL.joblib ROWS.pkl|ROWS.csv [--repeat 5]

Prints one JSON object. ``ROWS.csv`` is read with the schema loader (with or without Label).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # bytes vs KiB


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("rows")
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    import joblib
    import numpy as np
    import pandas as pd

    from goodware.data.schema import INPUT_COLUMNS, LABEL, parse_raw, read_raw_csv

    t_import = time.perf_counter() - t0
    rss_imports = peak_rss_mb()

    if args.rows.endswith(".csv"):
        raw = read_raw_csv(args.rows)
        df = parse_raw(raw, with_label=LABEL in raw.columns)
    else:
        df = pd.read_pickle(args.rows)
    X = df.loc[:, list(INPUT_COLUMNS)]
    rss_data = peak_rss_mb()

    t1 = time.perf_counter()
    pipeline = joblib.load(args.model)
    t_load = time.perf_counter() - t1
    rss_loaded = peak_rss_mb()

    times = []
    for _ in range(args.repeat):
        t2 = time.perf_counter()
        p = pipeline.predict_proba(X)[:, 1]
        times.append(time.perf_counter() - t2)
    print(
        json.dumps(
            {
                "rows": len(X),
                "import_seconds": round(t_import, 3),
                "load_seconds": round(t_load, 3),
                "predict_seconds_median": round(float(np.median(times)), 4),
                "peak_rss_mb_after_imports": round(rss_imports, 1),
                "peak_rss_mb_after_data": round(rss_data, 1),
                "peak_rss_mb_after_load": round(rss_loaded, 1),
                "peak_rss_mb": round(peak_rss_mb(), 1),
                "score_checksum": float(np.sum(p)),
            }
        )
    )


if __name__ == "__main__":
    main()
