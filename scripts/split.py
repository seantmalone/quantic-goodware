"""Split the raw dataset into a development set and a 20% group-aware stratified hold-out.

Rows are written unchanged (original text of every cell, original order within each part).
Writes data/dev.csv, data/holdout.csv and reports/split.json.
"""

from __future__ import annotations

import json

from goodware.data.schema import CLASS_NAMES, GROUP_KEY, LABEL, parse_raw, read_raw_csv
from goodware.data.source import (
    COMMIT,
    CSV_SHA256,
    DEV_CSV,
    HOLDOUT_CSV,
    RAW_CSV,
    REPORTS_DIR,
    ZIP_SHA256,
    ZIP_URL,
)
from goodware.data.split import HOLDOUT_FOLDS, SEED, holdout_split


def describe(df) -> dict:
    counts = df[LABEL].value_counts()
    return {
        "rows": len(df),
        "groups": int(df[GROUP_KEY].nunique()),
        "class_counts": {CLASS_NAMES[k]: int(counts.get(k, 0)) for k in CLASS_NAMES},
        "malware_fraction": round(float((df[LABEL] == 1).mean()), 4),
    }


def main() -> None:
    raw = read_raw_csv(RAW_CSV)
    df = parse_raw(raw)  # raises SchemaError if the file does not match the schema
    dev_idx, hold_idx = holdout_split(df[LABEL].to_numpy(), df[GROUP_KEY].to_numpy())

    dev, hold = df.iloc[dev_idx], df.iloc[hold_idx]
    shared = set(dev[GROUP_KEY]) & set(hold[GROUP_KEY])
    assert not shared, f"{len(shared)} SHA1 groups appear in both parts"
    assert len(dev_idx) + len(hold_idx) == len(df)

    DEV_CSV.parent.mkdir(parents=True, exist_ok=True)
    raw.iloc[dev_idx].to_csv(DEV_CSV, index=False)
    raw.iloc[hold_idx].to_csv(HOLDOUT_CSV, index=False)

    report = {
        "dataset": {
            "source": ZIP_URL,
            "commit": COMMIT,
            "zip_sha256": ZIP_SHA256,
            "csv_sha256": CSV_SHA256,
            **describe(df),
        },
        "method": (
            f"first test fold of StratifiedGroupKFold(n_splits={HOLDOUT_FOLDS}, shuffle=True, "
            f"random_state={SEED}) on {LABEL}, groups={GROUP_KEY}"
        ),
        "seed": SEED,
        "holdout_fraction": round(len(hold_idx) / len(df), 4),
        "dev": {"file": "data/dev.csv", **describe(dev)},
        "holdout": {"file": "data/holdout.csv", **describe(hold)},
        "groups_in_both_parts": len(shared),
        "no_group_in_both_parts": not shared,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "split.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("dev", "holdout", "groups_in_both_parts")}, indent=2))


if __name__ == "__main__":
    main()
