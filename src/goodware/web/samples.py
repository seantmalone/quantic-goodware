"""Bundled sample files and the "Try it" presets built from them.

Discovery: sample CSVs are ``<samples_dir>/*.csv`` and example records are
``<examples_dir>/<name>.json`` (``goodware.tools.list_examples``). A preset is shown only
when every file it needs exists, so the panel adapts to whatever is bundled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from goodware.tools import list_examples

SAMPLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.csv$")
MIN_ACCURACY_PLACEHOLDER = "{min_accuracy}"


def list_samples(samples_dir: Path | None) -> list[str]:
    if samples_dir is None or not Path(samples_dir).is_dir():
        return []
    return sorted(
        p.name
        for p in Path(samples_dir).glob("*.csv")
        if p.is_file() and SAMPLE_NAME_RE.match(p.name)
    )


def sample_path(samples_dir: Path | None, name: str) -> Path | None:
    """The path of a bundled sample, or None (unknown names never touch the filesystem)."""
    if not SAMPLE_NAME_RE.match(name) or name not in list_samples(samples_dir):
        return None
    return Path(samples_dir) / name  # type: ignore[arg-type]


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    hint: str
    prompt: str
    sample: str | None = None
    example: str | None = None
    extra_example: str | None = None
    asks_min_accuracy: bool = False

    def available(self, samples: list[str], examples: list[str]) -> bool:
        needs_ok = self.sample is None or self.sample in samples
        for name in (self.example, self.extra_example):
            needs_ok = needs_ok and (name is None or name in examples)
        return needs_ok


PRESETS: tuple[Preset, ...] = (
    Preset(
        key="example_malware",
        label="Classify the example malware record",
        hint="Single record · built-in example",
        prompt="Classify the built-in example record example:malware_example.",
        example="malware_example",
    ),
    Preset(
        key="example_goodware",
        label="Classify the example goodware record",
        hint="Single record · built-in example",
        prompt="Classify the built-in example record example:goodware_example.",
        example="goodware_example",
    ),
    Preset(
        key="batch",
        label="Classify the sample batch",
        hint="Batch · batch_unlabeled.csv",
        prompt="Classify every row of the attached file and summarise the counts.",
        sample="batch_unlabeled.csv",
    ),
    Preset(
        key="conditional",
        label="Evaluate, then classify if accuracy is high enough",
        hint="Labeled evaluation + conditional prediction · labeled_eval.csv",
        prompt=(
            "Evaluate the model on the attached labeled file. If the accuracy is at least "
            f"{MIN_ACCURACY_PLACEHOLDER}%, classify the built-in example record "
            "example:malware_example; otherwise do not classify it and tell me why."
        ),
        sample="labeled_eval.csv",
        example="malware_example",
        asks_min_accuracy=True,
    ),
    Preset(
        key="single_class",
        label="Evaluate a single-class file",
        hint="AUC undefined · labeled_single_class.csv",
        prompt="Evaluate the model on the attached labeled file.",
        sample="labeled_single_class.csv",
    ),
    Preset(
        key="missing_labels",
        label="Evaluate a file without labels",
        hint="Missing labels · unlabeled_for_eval.csv",
        prompt="Evaluate the model's accuracy on the attached file.",
        sample="unlabeled_for_eval.csv",
    ),
    Preset(
        key="invalid_rows",
        label="Classify a file with invalid rows",
        hint="Invalid input · batch_with_invalid_rows.csv",
        prompt=(
            "Classify every row of the attached file and tell me which rows were invalid and why."
        ),
        sample="batch_with_invalid_rows.csv",
    ),
)


def available_presets(samples_dir: Path | None, examples_dir: Path | None) -> list[Preset]:
    samples = list_samples(samples_dir)
    examples = list_examples(examples_dir)
    return [p for p in PRESETS if p.available(samples, examples)]
