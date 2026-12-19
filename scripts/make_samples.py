"""Build the bundled sample files and example records from the hold-out set.

Run only after the final hold-out evaluation (the brief allows reusing the hold-out file for
a deployment demonstration once it has been scored; it must not become a tuning set):

    .venv/bin/python scripts/make_samples.py            # uses the production model
    .venv/bin/python scripts/make_samples.py --no-model # skip the "classified correctly" check

Writes into ``samples/``:

- ``malware_example.json`` / ``goodware_example.json``: one record each (27 inputs, no
  Label) with a short ``ImportedSymbols``; with the model, rows it classifies correctly.
- ``batch_unlabeled.csv`` (200 rows, no Label), ``labeled_eval.csv`` (500 rows, both
  classes, stratified), ``labeled_single_class.csv`` (100 malware rows),
  ``unlabeled_for_eval.csv`` (50 rows, no Label), ``batch_with_invalid_rows.csv`` (30 rows,
  no Label, five cells deliberately broken), and ``README.md`` describing them.

Every draw is seeded and the files are disjoint (no row appears in two files). Cells are
copied as the original text. A file that would exceed the size budget is redrawn from rows
with shorter text fields; the README records when that happened.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goodware.data.schema import BY_NAME, INPUT_COLUMNS, LABEL, parse_raw, read_raw_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOLDOUT = ROOT / "data" / "holdout.csv"
HOLDOUT_REPORT = ROOT / "reports" / "holdout.json"  # written by the final evaluation
DEFAULT_OUT = ROOT / "samples"
SEED = 20261219
SIZE_BUDGET = 1_800_000  # bytes per CSV; comfortably under 2 MB
# Redraw caps on a row's text length, as quantiles of the pool (tried after an uncapped draw).
CAP_QUANTILES = (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
EXAMPLE_SYMBOL_CHARS = 1_500
EXAMPLE_CANDIDATES = 200

# (0-based row position in batch_with_invalid_rows.csv, column, broken value, description)
BROKEN_CELLS: tuple[tuple[int, str, str, str], ...] = (
    (2, "Size", "", "blank numeric cell (Size)"),
    (7, "Entropy", "high", "non-numeric text in a numeric cell (Entropy = 'high')"),
    (13, "NumberOfSections", "", "blank numeric cell (NumberOfSections)"),
    (19, "SizeOfCode", "n/a", "non-numeric text in a numeric cell (SizeOfCode = 'n/a')"),
    (25, "TimeDateStamp", "12.5", "non-integer in an integer column (TimeDateStamp = 12.5)"),
)


@dataclass(frozen=True)
class Sizes:
    batch: int = 200
    labeled_eval: int = 500
    single_class: int = 100
    unlabeled_for_eval: int = 50
    invalid_batch: int = 30


@dataclass
class Built:
    files: dict[str, int] = field(default_factory=dict)  # name -> bytes
    rows: dict[str, int] = field(default_factory=dict)
    caps: dict[str, int | None] = field(default_factory=dict)
    class_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    examples: dict[str, str] = field(default_factory=dict)  # name -> SHA1
    examples_checked_by_model: bool = False


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    return buf.getvalue().encode()


def text_length(raw: pd.DataFrame) -> pd.Series:
    return (
        raw["ImportedSymbols"].str.len() + raw["ImportedDlls"].str.len() + raw["Identify"].str.len()
    )


def record_from_row(row: pd.Series) -> dict[str, Any]:
    """A JSON-ready record of the 27 inputs with schema types (no Label)."""
    out: dict[str, Any] = {}
    for name in INPUT_COLUMNS:
        value = row[name]
        kind = BY_NAME[name].kind
        if kind == "int":
            out[name] = int(float(value))
        elif kind == "float":
            out[name] = float(value)
        else:
            out[name] = str(value)
    return out


def _draw(
    raw: pd.DataFrame,
    pool: pd.Index,
    n: int,
    seed: int,
    *,
    stratify: bool,
    drop_label: bool,
    name: str,
) -> tuple[pd.DataFrame, int | None]:
    """Draw ``n`` rows from ``pool`` (stratified by Label if asked) under the size budget."""
    lengths = text_length(raw)
    pool_lengths = lengths.loc[pool].to_numpy()
    caps: list[int | None] = [None]
    for q in CAP_QUANTILES:
        cap = int(np.quantile(pool_lengths, q))
        if cap not in caps:
            caps.append(cap)
    for attempt, cap in enumerate(caps):
        candidates = pool if cap is None else pool[lengths.loc[pool].to_numpy() <= cap]
        rng = np.random.default_rng(seed + attempt)
        if stratify:
            labels = raw.loc[pool, LABEL]
            fractions = labels.value_counts(normalize=True).sort_index()
            wanted = {lab: int(round(n * f)) for lab, f in fractions.items()}
            wanted[fractions.index[-1]] = n - sum(
                v for k, v in wanted.items() if k != fractions.index[-1]
            )
            parts = []
            for lab, k in wanted.items():
                cands = candidates[raw.loc[candidates, LABEL].to_numpy() == lab]
                if len(cands) < k:
                    raise ValueError(f"{name}: not enough rows of Label {lab} ({len(cands)} < {k})")
                parts.append(rng.choice(cands.to_numpy(), size=k, replace=False))
            chosen = np.concatenate(parts)
            rng.shuffle(chosen)
        else:
            if len(candidates) < n:
                raise ValueError(f"{name}: not enough rows ({len(candidates)} < {n})")
            chosen = rng.choice(candidates.to_numpy(), size=n, replace=False)
        frame = raw.loc[chosen]
        if drop_label:
            frame = frame.drop(columns=[LABEL])
        if len(to_csv_bytes(frame)) <= SIZE_BUDGET:
            return frame.reset_index(drop=True), cap
    raise ValueError(f"{name}: no draw fits in {SIZE_BUDGET:,} bytes")


def pick_examples(
    raw: pd.DataFrame, pool: pd.Index, model: Any | None, seed: int
) -> dict[int, pd.Index]:
    """One row per class with short text, classified correctly by the model if given."""
    rng = np.random.default_rng(seed)
    short = pool[raw.loc[pool, "ImportedSymbols"].str.len().to_numpy() <= EXAMPLE_SYMBOL_CHARS]
    picked: dict[int, pd.Index] = {}
    for label in (1, 0):
        cands = short[raw.loc[short, LABEL].astype(int).to_numpy() == label]
        if len(cands) == 0:
            raise ValueError(f"no short-text candidate rows with Label {label}")
        order = rng.permutation(cands.to_numpy())[:EXAMPLE_CANDIDATES]
        if model is not None:
            features = parse_raw(raw.loc[order, list(INPUT_COLUMNS)], with_label=False)
            predicted = np.asarray(model.predict(features)).astype(int)
            order = order[predicted == label]
            if len(order) == 0:
                raise ValueError(
                    f"the model classifies none of the Label {label} candidates correctly"
                )
        picked[label] = pd.Index(order[:1])
    return picked


def build_samples(
    raw: pd.DataFrame,
    out_dir: Path,
    *,
    model: Any | None = None,
    sizes: Sizes = Sizes(),
    seed: int = SEED,
    source_name: str = "data/holdout.csv",
) -> Built:
    """Write every sample file into ``out_dir`` from a raw (all-text) labeled frame."""
    raw = raw.reset_index(drop=True)
    parse_raw(raw, with_label=True)  # the source must match the schema exactly
    out_dir.mkdir(parents=True, exist_ok=True)
    built = Built(examples_checked_by_model=model is not None)
    used: set[int] = set()

    def remaining() -> pd.Index:
        return raw.index[~raw.index.isin(list(used))]

    def take(frame_index: pd.Index) -> None:
        used.update(int(i) for i in frame_index)

    # Examples.
    examples = pick_examples(raw, remaining(), model, seed)
    for label, name in ((1, "malware_example"), (0, "goodware_example")):
        idx = examples[label]
        record = record_from_row(raw.loc[idx[0]])
        (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
        built.examples[name] = record["SHA1"]
        take(idx)

    labels = raw[LABEL].astype(int)

    def write(name: str, frame: pd.DataFrame, cap: int | None) -> None:
        data = to_csv_bytes(frame)
        (out_dir / name).write_bytes(data)
        built.files[name] = len(data)
        built.rows[name] = len(frame)
        built.caps[name] = cap
        if LABEL in frame:
            counts = frame[LABEL].astype(int).value_counts()
            built.class_counts[name] = {
                "goodware": int(counts.get(0, 0)),
                "malware": int(counts.get(1, 0)),
            }

    def draw(name, n, *, pool=None, stratify=False, drop_label=True, offset=0):
        pool = remaining() if pool is None else pool
        before = set(pool)
        frame, cap = _draw(
            raw.assign(_pos=raw.index),
            pool,
            n,
            seed + offset,
            stratify=stratify,
            drop_label=drop_label,
            name=name,
        )
        positions = pd.Index(frame.pop("_pos"))
        assert set(positions) <= before
        take(positions)
        return frame, cap

    frame, cap = draw(
        "labeled_eval.csv", sizes.labeled_eval, stratify=True, drop_label=False, offset=100
    )
    write("labeled_eval.csv", frame, cap)

    malware_pool = remaining()[labels.loc[remaining()].to_numpy() == 1]
    frame, cap = draw(
        "labeled_single_class.csv",
        sizes.single_class,
        pool=malware_pool,
        drop_label=False,
        offset=200,
    )
    write("labeled_single_class.csv", frame, cap)

    frame, cap = draw("batch_unlabeled.csv", sizes.batch, offset=300)
    write("batch_unlabeled.csv", frame, cap)

    frame, cap = draw("unlabeled_for_eval.csv", sizes.unlabeled_for_eval, offset=400)
    write("unlabeled_for_eval.csv", frame, cap)

    frame, cap = draw("batch_with_invalid_rows.csv", sizes.invalid_batch, offset=500)
    frame = frame.copy()
    for position, column, value, _ in BROKEN_CELLS:
        if position < len(frame):
            frame.loc[position, column] = value
    write("batch_with_invalid_rows.csv", frame, cap)

    (out_dir / "README.md").write_text(readme(built, sizes, source_name))
    return built


def readme(built: Built, sizes: Sizes, source_name: str) -> str:
    def size(name: str) -> str:
        note = f"{built.files[name] / 1024:,.0f} KB"
        cap = built.caps.get(name)
        if cap is not None:
            note += f"; drawn from rows whose text fields total at most {cap:,} characters"
        return f" ({note})."

    lc = built.class_counts
    eval_counts = lc["labeled_eval.csv"]
    table = [
        ("malware_example.json", "1", "no",
         "Pre-filled record (true class malware): `example:malware_example`."),
        ("goodware_example.json", "1", "no",
         "Pre-filled record (true class goodware): `example:goodware_example`."),
        ("batch_unlabeled.csv", None, "no", "Batch prediction" + size("batch_unlabeled.csv")),
        ("labeled_eval.csv", None, "yes",
         f"Labeled evaluation, stratified: {eval_counts['goodware']} goodware, "
         f"{eval_counts['malware']} malware" + size("labeled_eval.csv")),
        ("labeled_single_class.csv", None, "yes",
         "Only malware rows: AUC is undefined and the other metrics are reported"
         + size("labeled_single_class.csv")),
        ("unlabeled_for_eval.csv", None, "no",
         "Asking for an evaluation of this file shows the missing-labels handling"
         + size("unlabeled_for_eval.csv")),
        ("batch_with_invalid_rows.csv", None, "no",
         "Batch with deliberately broken cells; those rows are reported as invalid with a "
         "reason, never dropped" + size("batch_with_invalid_rows.csv")),
    ]  # fmt: skip
    rows = "\n".join(
        f"| `{name}` | {n or built.rows[name]} | {label} | {purpose} |"
        for name, n, label, purpose in table
    )
    broken = "\n".join(
        f"- row {pos + 1}: {desc}" for pos, _, _, desc in BROKEN_CELLS if pos < sizes.invalid_batch
    )
    checked = (
        "Both are rows the production model classifies correctly."
        if built.examples_checked_by_model
        else "They were chosen without checking the model's prediction."
    )
    return f"""# Sample files

Small files for trying every task of the app without preparing data. They are rows of the
project's hold-out set (`{source_name}`), taken after the final hold-out evaluation, from the
Brazilian malware dataset (Ceschin et al., "The Need for Speed: An Analysis of Brazilian
Malware Classifiers", IEEE Security & Privacy, 2018). They are feature records only (PE
header values and import lists); there are no executables here.

Generated by `scripts/make_samples.py` (seeded, deterministic). No row appears in more than
one file. Rows are numbered from 1 below the header. `Label` is 0 for goodware and 1 for
malware.

| File | Rows | Label column | Purpose |
|---|---|---|---|
{rows}

Example SHA1s: malware `{built.examples["malware_example"]}`, goodware
`{built.examples["goodware_example"]}`. Each example has an `ImportedSymbols` list of at most
{EXAMPLE_SYMBOL_CHARS:,} characters so the file stays readable. {checked}

Broken cells in `batch_with_invalid_rows.csv`:

{broken}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-model", action="store_true", help="do not load the production model")
    args = parser.parse_args(argv)
    if not HOLDOUT_REPORT.is_file():
        print(
            f"{HOLDOUT_REPORT.name} not found: samples are drawn from hold-out rows, so this "
            "script runs only after the final hold-out evaluation (`make eval`)."
        )
        return 1
    if not args.holdout.is_file():
        print(f"{args.holdout} not found: run `make data` (and the final evaluation) first.")
        return 1
    model = None
    if not args.no_model:
        from goodware.ml.artifact import load_production  # type: ignore[import-not-found]

        model = load_production()
    raw = read_raw_csv(args.holdout)
    holdout = args.holdout.resolve()
    source = str(holdout.relative_to(ROOT)) if holdout.is_relative_to(ROOT) else holdout.name
    built = build_samples(raw, args.out, model=model, source_name=source)
    for name, size in built.files.items():
        print(f"{name}: {built.rows[name]} rows, {size:,} bytes")
    print(f"examples: {built.examples}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
