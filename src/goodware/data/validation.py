"""Validation of uploaded data against the saved schema, with per-row outcomes.

``schema.load_csv`` rejects a whole file on the first bad cell, which suits training data.
Uploads need a different contract:

- **File-level problems** stop processing and are reported as one :class:`FileIssue`
  with a machine-readable ``code`` and a human ``message``: not a CSV / unparseable,
  too large, empty, over the row cap, missing input columns, unexpected columns, and
  (only when a label is required) no ``Label`` column.
- **Row-level problems** never drop a row. A row with a blank or non-numeric numeric cell,
  or (when labels are used) a label other than 0/1, is marked ``invalid`` with a reason
  that names the column. Valid rows are parsed to schema types for the model.
- A ``Label`` column in a file used for prediction is ignored for inference; the result
  says so (``label_ignored``) and label values are not checked.

Rows are numbered from 1 in data order (the header is not counted), matching what a user
sees when opening the CSV in a spreadsheet minus the header line.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import BY_NAME, CLASS_NAMES, GROUP_KEY, INPUT_COLUMNS, LABEL, parse_raw

DEFAULT_MAX_ROWS = 10_000
DEFAULT_MAX_BYTES = 20 * 1024 * 1024
_REASON_VALUE_CHARS = 30
_MAX_REASONS_PER_ROW = 3


@dataclass(frozen=True)
class FileIssue:
    """A file-level validation failure: ``code`` is stable, ``message`` is for people."""

    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class FileValidationError(ValueError):
    def __init__(self, issue: FileIssue):
        self.issue = issue
        super().__init__(issue.message)


@dataclass
class ValidatedFile:
    """Outcome of validating one CSV.

    ``raw`` keeps every cell as text, one row per data row (index 0..n-1).
    ``status[i]`` is ``"valid"`` or ``"invalid"``; ``reasons[i]`` is ``""`` for valid rows.
    ``features`` holds the valid rows parsed to schema types (27 input columns, no Label),
    indexed by their 0-based position in ``raw``. ``labels`` (only when ``use_label``)
    holds the integer labels of the valid rows, aligned with ``features``.
    """

    raw: pd.DataFrame
    status: list[str]
    reasons: list[str]
    features: pd.DataFrame
    has_label: bool
    label_ignored: bool
    labels: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return len(self.raw)

    @property
    def n_valid(self) -> int:
        return len(self.features)

    @property
    def n_invalid(self) -> int:
        return self.n_rows - self.n_valid

    def sha1(self, position: int) -> str:
        if GROUP_KEY in self.raw.columns:
            return display_identifier(self.raw[GROUP_KEY].iat[position])
        return ""


def display_identifier(value: object, limit: int = 64) -> str:
    """A row identifier safe to echo: letters and digits only, at most ``limit`` chars.

    SHA1 values are 40 hex digits; anything else in an uploaded SHA1 cell (for example text
    meant as instructions to the AI model) is stripped before it appears in tool output.
    """
    return re.sub(r"[^0-9A-Za-z]", "", str(value))[:limit]


def _short(value: str) -> str:
    value = value.replace("\n", " ")
    if len(value) > _REASON_VALUE_CHARS:
        return value[:_REASON_VALUE_CHARS] + "…"
    return value


def read_csv_bytes(data: bytes, *, max_bytes: int = DEFAULT_MAX_BYTES) -> pd.DataFrame:
    """Decode and parse CSV bytes with every cell as text; raise FileValidationError."""
    if len(data) > max_bytes:
        raise FileValidationError(
            FileIssue(
                "file_too_large",
                f"The file is {len(data):,} bytes; the limit is {max_bytes:,} bytes.",
            )
        )
    if not data.strip():
        raise FileValidationError(FileIssue("empty_file", "The file is empty."))
    try:
        data.decode("utf-8")  # check only; the decoded copy is not kept
    except UnicodeDecodeError:
        raise FileValidationError(
            FileIssue("not_csv", "The file is not UTF-8 text, so it cannot be read as a CSV.")
        ) from None
    if b"\x00" in data:
        raise FileValidationError(
            FileIssue("not_csv", "The file contains binary data and is not a CSV.")
        )
    # Parse from the bytes through a decoding reader: an io.StringIO of the whole text
    # can store it at up to 4 bytes per character (80 MB for a 20 MB upload). newline="\n"
    # splits and translates lines exactly as io.StringIO's default did.
    try:
        raw = pd.read_csv(
            io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="\n"),
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            engine="python",
            on_bad_lines="error",
            quoting=csv.QUOTE_MINIMAL,
        )
    except pd.errors.EmptyDataError:
        raise FileValidationError(FileIssue("empty_file", "The file has no header row.")) from None
    except (pd.errors.ParserError, csv.Error, ValueError) as exc:
        raise FileValidationError(
            FileIssue("not_csv", f"The file could not be parsed as a CSV: {_short(str(exc))}")
        ) from None
    raw.columns = [str(c).strip() for c in raw.columns]
    return raw


def check_columns(raw: pd.DataFrame, *, require_label: bool) -> None:
    """Raise FileValidationError for missing, unexpected or (if required) absent Label."""
    columns = list(raw.columns)
    duplicated = sorted({c for c in columns if columns.count(c) > 1})
    if duplicated:
        raise FileValidationError(
            FileIssue("duplicate_columns", f"Columns appear more than once: {duplicated}.")
        )
    allowed = set(INPUT_COLUMNS) | {LABEL}
    missing = [c for c in INPUT_COLUMNS if c not in columns]
    unexpected = [c for c in columns if c not in allowed]
    if missing:
        raise FileValidationError(
            FileIssue(
                "missing_columns",
                f"{len(missing)} required input column(s) are missing: {missing}.",
            )
        )
    if unexpected:
        raise FileValidationError(
            FileIssue(
                "unexpected_columns",
                f"The file has column(s) that are not in the schema: {unexpected[:10]}.",
            )
        )
    if require_label and LABEL not in columns:
        raise FileValidationError(
            FileIssue(
                "missing_label",
                "The file has no Label column. Evaluation needs a labeled CSV with true labels "
                "(0 = goodware, 1 = malware).",
            )
        )


def _numeric_problems(raw: pd.DataFrame, name: str) -> pd.Series:
    """Per-row reason for one numeric column ('' when the cell is fine)."""
    kind = BY_NAME[name].kind
    s = raw[name].astype(str)
    values = pd.to_numeric(s.str.strip(), errors="coerce")
    finite = values.notna() & np.isfinite(values.fillna(0.0))
    bad = ~finite
    if kind == "int":
        bad |= finite & (values % 1 != 0)
    reasons = pd.Series("", index=raw.index, dtype=object)
    expected = "an integer" if kind == "int" else "a number"
    for i in np.flatnonzero(bad.to_numpy()):
        cell = s.iloc[i]
        if cell.strip() == "":
            reasons.iloc[i] = f"{name}: empty (must be {expected})"
        else:
            reasons.iloc[i] = f"{name}: {_short(cell)!r} is not {expected}"
    return reasons


def _label_problems(raw: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    s = raw[LABEL].astype(str).str.strip()
    numeric = pd.to_numeric(s, errors="coerce")
    labels = numeric.where(numeric.isin(list(CLASS_NAMES)))  # 0/1 (also "1.0"), else NaN
    reasons = pd.Series("", index=raw.index, dtype=object)
    for i in np.flatnonzero(labels.isna().to_numpy()):
        cell = s.iloc[i]
        shown = "empty" if cell == "" else f"{_short(cell)!r} is not 0 or 1"
        reasons.iloc[i] = f"{LABEL}: {shown}"
    return labels, reasons


def validate_frame(raw: pd.DataFrame, *, use_label: bool) -> ValidatedFile:
    """Row-level validation of a raw text frame whose columns already passed check_columns."""
    has_label = LABEL in raw.columns
    raw = raw.reset_index(drop=True)
    problems: list[list[str]] = [[] for _ in range(len(raw))]
    for name in INPUT_COLUMNS:
        if BY_NAME[name].kind == "text":
            continue
        reasons = _numeric_problems(raw, name)
        for i in np.flatnonzero((reasons != "").to_numpy()):
            problems[i].append(reasons.iloc[i])
    label_values = None
    if use_label:
        label_values, label_reasons = _label_problems(raw)
        for i in np.flatnonzero((label_reasons != "").to_numpy()):
            problems[i].append(label_reasons.iloc[i])

    status, reasons_out = [], []
    for p in problems:
        if p:
            status.append("invalid")
            extra = (
                f" (+{len(p) - _MAX_REASONS_PER_ROW} more)" if len(p) > _MAX_REASONS_PER_ROW else ""
            )
            reasons_out.append("; ".join(p[:_MAX_REASONS_PER_ROW]) + extra)
        else:
            status.append("valid")
            reasons_out.append("")

    valid_idx = [i for i, s in enumerate(status) if s == "valid"]
    subset = raw.loc[valid_idx, list(INPUT_COLUMNS)]
    features = parse_raw(subset, with_label=False) if valid_idx else _empty_features()
    labels = None
    if use_label and label_values is not None:
        labels = label_values.loc[valid_idx].astype("int64").to_numpy()

    notes = []
    label_ignored = has_label and not use_label
    if label_ignored:
        notes.append("The Label column was ignored: predictions use only the 27 input columns.")
    return ValidatedFile(
        raw=raw,
        status=status,
        reasons=reasons_out,
        features=features,
        has_label=has_label,
        label_ignored=label_ignored,
        labels=labels,
        notes=notes,
    )


def _empty_features() -> pd.DataFrame:
    empty = pd.DataFrame({c: pd.Series([], dtype=str) for c in INPUT_COLUMNS})
    return parse_raw(empty, with_label=False)


def validate_csv(
    data: bytes,
    *,
    use_label: bool,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> ValidatedFile:
    """Validate CSV bytes for prediction (``use_label=False``) or evaluation (``True``).

    Raises FileValidationError for file-level problems; otherwise returns per-row outcomes.
    """
    raw = read_csv_bytes(data, max_bytes=max_bytes)
    check_columns(raw, require_label=use_label)
    if len(raw) == 0:
        raise FileValidationError(FileIssue("empty_file", "The file has a header but no rows."))
    if len(raw) > max_rows:
        raise FileValidationError(
            FileIssue(
                "too_many_rows",
                f"The file has {len(raw):,} data rows; the limit is {max_rows:,}.",
            )
        )
    return validate_frame(raw, use_label=use_label)


# --- single inline record ---------------------------------------------------------------


@dataclass(frozen=True)
class RecordProblems:
    missing: list[str]
    unexpected: list[str]
    type_errors: list[str]
    label_supplied: bool

    def message(self) -> str:
        parts = []
        if self.label_supplied:
            parts.append("Label is the true class and is not accepted as a model input")
        if self.missing:
            parts.append(f"missing feature(s): {self.missing}")
        if self.unexpected:
            parts.append(f"unexpected name(s): {self.unexpected}")
        if self.type_errors:
            parts.append("type errors: " + "; ".join(self.type_errors[:8]))
        return "; ".join(parts) + "."


class RecordValidationError(ValueError):
    def __init__(self, problems: RecordProblems):
        self.problems = problems
        super().__init__(problems.message())


def _check_value(name: str, value: object) -> str:
    col = BY_NAME[name]
    if col.kind == "text":
        if not isinstance(value, str):
            return f"{name} must be a string (may be empty)"
        return ""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return f"{name} must be a number, got {type(value).__name__}"
    if not math.isfinite(value):
        return f"{name} must be finite"
    if col.kind == "int" and float(value) % 1 != 0:
        return f"{name} must be an integer, got {value}"
    return ""


def validate_record(record: object) -> pd.DataFrame:
    """Validate one inline record (a JSON object of the 27 input names) -> one-row frame.

    Rules: names must match the schema exactly (missing and unexpected names are both
    reported); numeric fields must be JSON numbers (integers where the schema says int);
    text fields must be strings and may be empty; ``Label`` is rejected as an input.
    """
    if not isinstance(record, dict):
        raise RecordValidationError(
            RecordProblems([], [], ["record must be a JSON object of feature values"], False)
        )
    label_supplied = LABEL in record
    names = [k for k in record if k != LABEL]
    missing = [c for c in INPUT_COLUMNS if c not in record]
    unexpected = [str(k) for k in names if k not in BY_NAME][:10]
    type_errors = [
        e
        for name in INPUT_COLUMNS
        if name in record
        for e in [_check_value(name, record[name])]
        if e
    ]
    if missing or unexpected or type_errors or label_supplied:
        raise RecordValidationError(
            RecordProblems(missing, unexpected, type_errors, label_supplied)
        )
    row = {}
    for name in INPUT_COLUMNS:
        value = record[name]
        if BY_NAME[name].kind == "text":
            row[name] = value
        elif BY_NAME[name].kind == "int":
            row[name] = str(int(value))
        else:
            row[name] = repr(float(value))
    return parse_raw(pd.DataFrame([row], dtype=str), with_label=False)
