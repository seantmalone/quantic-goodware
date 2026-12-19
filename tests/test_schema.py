import io

import pandas as pd
import pytest

from goodware.data.schema import (
    CLASS_NAMES,
    COLUMNS,
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    INPUT_COLUMNS,
    LABEL,
    NUMERIC_FEATURES,
    TEXT_FEATURES,
    SchemaError,
    load_csv,
    parse_raw,
    verify_schema,
)

TEXT_VALUES = {
    "FirstSeenDate": "2014-05-01",
    "Identify": "upx v0.89.6",
    "ImportedDlls": "kernel32.dll user32.dll",
    "ImportedSymbols": "getprocaddress loadlibrarya",
    "SHA1": "a" * 40,
}


def raw_row(**overrides: str) -> dict[str, str]:
    row = {}
    for c in COLUMNS:
        if c.kind == "text":
            row[c.name] = TEXT_VALUES[c.name]
        elif c.kind == "float":
            row[c.name] = "6.25"
        else:
            row[c.name] = "1" if c.name == LABEL else "4096"
    row.update(overrides)
    return row


def to_csv(rows: list[dict[str, str]]) -> io.StringIO:
    return io.StringIO(pd.DataFrame(rows, dtype=str).to_csv(index=False))


def test_schema_shape_and_roles():
    assert len(INPUT_COLUMNS) == 27
    assert LABEL not in INPUT_COLUMNS
    assert set(EXCLUDED_COLUMNS) == {"SHA1", "FirstSeenDate"}
    assert set(TEXT_FEATURES) == {"Identify", "ImportedDlls", "ImportedSymbols"}
    assert len(NUMERIC_FEATURES) == 22
    assert set(FEATURE_COLUMNS) == set(NUMERIC_FEATURES) | set(TEXT_FEATURES)
    assert CLASS_NAMES == {0: "goodware", 1: "malware"}


def test_valid_csv_loads_with_types():
    df = load_csv(to_csv([raw_row(), raw_row(Label="0")]))
    assert list(df.columns) == [c.name for c in COLUMNS]
    assert df["Size"].dtype == "int64"
    assert df["Entropy"].dtype == "float64"
    assert df[LABEL].tolist() == [1, 0]
    verify_schema(df)


def test_empty_text_cells_stay_empty_strings():
    rows = [raw_row(Identify="", ImportedDlls="", ImportedSymbols=""), raw_row(Identify="NA")]
    df = load_csv(to_csv(rows))
    assert df.loc[0, "Identify"] == ""
    assert df.loc[0, "ImportedSymbols"] == ""
    assert df.loc[1, "Identify"] == "NA"  # literal text, not a missing marker
    assert not df.isna().any().any()


def test_empty_numeric_cell_is_rejected():
    with pytest.raises(SchemaError, match=r"Size: 1 empty or non-integer values \(first at row 2"):
        load_csv(to_csv([raw_row(), raw_row(Size="")]))


@pytest.mark.parametrize(
    ("column", "value"), [("Size", "abc"), ("Size", "1.5"), ("Entropy", "high")]
)
def test_non_numeric_values_are_rejected(column, value):
    with pytest.raises(SchemaError, match=column):
        load_csv(to_csv([raw_row(**{column: value})]))


def test_missing_and_unexpected_columns_are_reported_together():
    row = raw_row()
    del row["Entropy"]
    row["Extra"] = "x"
    with pytest.raises(SchemaError) as exc:
        load_csv(to_csv([row]))
    assert any("missing columns: ['Entropy']" in p for p in exc.value.problems)
    assert any("unexpected columns: ['Extra']" in p for p in exc.value.problems)


def test_label_required_or_forbidden():
    row = raw_row()
    unlabeled = {k: v for k, v in row.items() if k != LABEL}
    with pytest.raises(SchemaError, match="missing columns: \\['Label'\\]"):
        load_csv(to_csv([unlabeled]))
    df = load_csv(to_csv([unlabeled]), with_label=False)
    assert LABEL not in df.columns
    with pytest.raises(SchemaError, match="unexpected columns: \\['Label'\\]"):
        load_csv(to_csv([row]), with_label=False)


def test_label_outside_class_mapping_is_rejected():
    with pytest.raises(SchemaError, match="outside class mapping"):
        load_csv(to_csv([raw_row(Label="2")]))


def test_verify_schema_rejects_nan_and_wrong_types():
    df = parse_raw(pd.DataFrame([raw_row()], dtype=str))
    with_nan = df.copy()
    with_nan["Identify"] = None
    with pytest.raises(SchemaError, match="Identify: 1 missing values"):
        verify_schema(with_nan)
    wrong_type = df.copy()
    wrong_type["Size"] = "4096"
    with pytest.raises(SchemaError, match="Size: expected numeric dtype"):
        verify_schema(wrong_type)
    non_integral = df.copy()
    non_integral["Size"] = 1.5
    with pytest.raises(SchemaError, match="Size: expected integer values"):
        verify_schema(non_integral)
