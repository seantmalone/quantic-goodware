"""Feature schema: the single source of truth for column names, types and roles.

Representation of empty values (decided once, used everywhere):
- Text columns hold Python strings. An empty cell is the empty string ``""``, never NaN.
  The loader reads every cell as text with NA detection switched off, so strings such as
  ``""``, ``"NA"`` or ``"null"`` stay literal text.
- Numeric columns may not be empty. A blank or non-numeric cell is a schema error, not NaN.
- After loading, no column contains NaN; ``verify_schema`` rejects any frame that does.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from os import PathLike
from typing import Literal

import numpy as np
import pandas as pd

Kind = Literal["int", "float", "text"]
Role = Literal["feature", "identifier", "excluded", "target"]


@dataclass(frozen=True)
class Column:
    name: str
    kind: Kind
    role: Role
    may_be_empty: bool = False
    description: str = ""


def _int(name: str, description: str = "") -> Column:
    return Column(name, "int", "feature", False, description)


def _text(name: str, role: Role, description: str) -> Column:
    return Column(name, "text", role, True, description)


# Order follows the CSV header of brazilian-malware.csv (alphabetical).
COLUMNS: tuple[Column, ...] = (
    _int("BaseOfCode"),
    _int("BaseOfData"),
    _int("Characteristics", "COFF characteristics bit flags"),
    _int("DllCharacteristics", "optional-header DLL characteristics bit flags"),
    Column("Entropy", "float", "feature", False, "byte entropy of the file, 0-8"),
    _int("FileAlignment"),
    _text(
        "FirstSeenDate",
        "excluded",
        "YYYY-MM-DD the sample was first seen; records collection, not the file (leakage)",
    ),
    _text("Identify", "feature", "packer/compiler signature; often empty"),
    _int("ImageBase"),
    _text("ImportedDlls", "feature", "space-separated imported DLL names"),
    _text("ImportedSymbols", "feature", "space-separated imported function names; can be ~100 KB"),
    Column("Label", "int", "target", False, "0 = goodware, 1 = malware"),
    _int("Machine", "target CPU type"),
    _int("Magic", "optional-header magic"),
    _int("NumberOfRvaAndSizes"),
    _int("NumberOfSections"),
    _int("NumberOfSymbols"),
    _int("PE_TYPE"),
    _int("PointerToSymbolTable"),
    _text("SHA1", "identifier", "SHA-1 of the file; row identifier and CV group key"),
    _int("Size", "file size in bytes"),
    _int("SizeOfCode"),
    _int("SizeOfHeaders"),
    _int("SizeOfImage"),
    _int("SizeOfInitializedData"),
    _int("SizeOfOptionalHeader"),
    _int("SizeOfUninitializedData"),
    _int("TimeDateStamp", "COFF header timestamp, seconds since 1970 (set by the linker)"),
)

BY_NAME: dict[str, Column] = {c.name: c for c in COLUMNS}

LABEL = "Label"
GROUP_KEY = "SHA1"
CLASS_NAMES: dict[int, str] = {0: "goodware", 1: "malware"}
POSITIVE_CLASS = 1  # malware; AUC is computed from this class's score

INPUT_COLUMNS: tuple[str, ...] = tuple(c.name for c in COLUMNS if c.role != "target")
FEATURE_COLUMNS: tuple[str, ...] = tuple(c.name for c in COLUMNS if c.role == "feature")
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    c.name for c in COLUMNS if c.role == "feature" and c.kind != "text"
)
TEXT_FEATURES: tuple[str, ...] = tuple(
    c.name for c in COLUMNS if c.role == "feature" and c.kind == "text"
)
EXCLUDED_COLUMNS: tuple[str, ...] = tuple(
    c.name for c in COLUMNS if c.role in ("identifier", "excluded")
)

assert len(INPUT_COLUMNS) == 27, "the brief specifies 27 input attributes"


class SchemaError(ValueError):
    """Raised when a frame or CSV does not match the schema. ``problems`` lists every issue."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def _expected_columns(with_label: bool) -> list[str]:
    return [c.name for c in COLUMNS if with_label or c.role != "target"]


def verify_schema(df: pd.DataFrame, *, with_label: bool = True) -> None:
    """Check a typed frame against the schema; raise SchemaError listing all problems.

    Checks: exact column set (Label required when ``with_label``, forbidden otherwise),
    no missing values anywhere, numeric dtypes, integral int columns, text columns holding
    strings, empty strings only where allowed, and Label values in the class mapping.
    """
    problems: list[str] = []
    expected = _expected_columns(with_label)
    missing = [c for c in expected if c not in df.columns]
    unexpected = [c for c in df.columns if c not in expected]
    if missing:
        problems.append(f"missing columns: {missing}")
    if unexpected:
        problems.append(f"unexpected columns: {unexpected}")

    for name in expected:
        if name not in df.columns:
            continue
        col, s = BY_NAME[name], df[name]
        n_na = int(s.isna().sum())
        if n_na:
            problems.append(f"{name}: {n_na} missing values")
            continue
        if col.kind == "text":
            if not all(isinstance(v, str) for v in s):
                problems.append(f"{name}: expected text values")
            elif not col.may_be_empty and (s == "").any():
                problems.append(f"{name}: {int((s == '').sum())} empty values not allowed")
        elif not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            problems.append(f"{name}: expected numeric dtype, got {s.dtype}")
        elif (
            col.kind == "int"
            and not pd.api.types.is_integer_dtype(s)
            and not (np.all(np.isfinite(s)) and np.all(np.mod(s, 1) == 0))
        ):
            problems.append(f"{name}: expected integer values")

    if with_label and LABEL in df.columns and not df[LABEL].isna().any():
        bad = sorted(set(df[LABEL].unique()) - set(CLASS_NAMES))
        if bad:
            problems.append(f"{LABEL}: values {bad[:5]} outside class mapping {CLASS_NAMES}")

    if problems:
        raise SchemaError(problems)


def read_raw_csv(source: str | PathLike[str] | io.IOBase) -> pd.DataFrame:
    """Read a CSV with every cell as a string and no NA conversion (empty cell -> "")."""
    return pd.read_csv(source, dtype=str, keep_default_na=False, na_filter=False)


def parse_raw(raw: pd.DataFrame, *, with_label: bool = True) -> pd.DataFrame:
    """Convert a raw all-string frame to schema types, then verify it.

    Columns are returned in schema order. Int columns become int64, Entropy float64,
    text columns stay strings. Unparseable numeric cells raise SchemaError naming the
    column, the count and the first offending 1-based data row.
    """
    problems: list[str] = []
    expected = _expected_columns(with_label)
    missing = [c for c in expected if c not in raw.columns]
    unexpected = [c for c in raw.columns if c not in expected]
    if missing:
        problems.append(f"missing columns: {missing}")
    if unexpected:
        problems.append(f"unexpected columns: {unexpected}")
    if problems:
        raise SchemaError(problems)

    out = {}
    for name in expected:
        col, s = BY_NAME[name], raw[name]
        if col.kind == "text":
            out[name] = s.astype(object)
            continue
        values = pd.to_numeric(s.str.strip(), errors="coerce")
        bad = values.isna()
        if col.kind == "int":
            bad |= values.notna() & (values % 1 != 0)
        if bad.any():
            first = int(np.flatnonzero(bad.to_numpy())[0]) + 1
            expected_kind = "integer" if col.kind == "int" else "numeric"
            problems.append(
                f"{name}: {int(bad.sum())} empty or non-{expected_kind}"
                f" values (first at row {first}: {s.iloc[first - 1][:30]!r})"
            )
            continue
        out[name] = values.astype("int64" if col.kind == "int" else "float64")
    if problems:
        raise SchemaError(problems)

    df = pd.DataFrame(out, index=raw.index)
    verify_schema(df, with_label=with_label)
    return df


def load_csv(source: str | PathLike[str] | io.IOBase, *, with_label: bool = True) -> pd.DataFrame:
    """Load and validate a dataset CSV (see module docstring for the empty-value rule)."""
    return parse_raw(read_raw_csv(source), with_label=with_label)
