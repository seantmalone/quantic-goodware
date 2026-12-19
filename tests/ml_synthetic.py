"""Small synthetic frames with the real schema, for fast ML unit tests (no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from goodware.data.schema import COLUMNS, INPUT_COLUMNS, LABEL

GOOD_DLLS = ["kernel32.dll", "user32.dll", "gdi32.dll", "msvcrt.dll", "comctl32.dll"]
BAD_DLLS = ["kernel32.dll", "wininet.dll", "advapi32.dll", "ws2_32.dll", "shell32.dll"]
GOOD_SYMS = [f"goodfn{i}" for i in range(80)]
BAD_SYMS = [f"badfn{i}" for i in range(80)]
IDENTIFY = ["", "borland delphi 3.0", "microsoft visual c++ 8", "upx v3.0", "nsis installer"]


def synthetic_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Rows with all 27 inputs plus Label; class depends on numerics and imported tokens."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.58).astype(np.int64)
    data: dict[str, object] = {}
    for col in COLUMNS:
        if col.name == LABEL:
            data[col.name] = y
        elif col.name in ("Magic", "PE_TYPE", "SizeOfOptionalHeader"):
            data[col.name] = np.full(n, 267, dtype=np.int64)  # constant, as in the dataset
        elif col.kind == "int":
            base = rng.integers(0, 2**31, size=n, dtype=np.int64)
            data[col.name] = base + y * rng.integers(0, 2**20, size=n, dtype=np.int64)
        elif col.kind == "float":  # Entropy
            data[col.name] = np.clip(rng.normal(5.5 + 1.5 * y, 0.8), 0, 8)

    def tokens(pool_good, pool_bad, k):
        return [
            " ".join(rng.choice(pool_bad if label else pool_good, size=k, replace=True))
            for label in y
        ]

    data["ImportedDlls"] = tokens(GOOD_DLLS, BAD_DLLS, 4)
    data["ImportedSymbols"] = tokens(GOOD_SYMS, BAD_SYMS, 12)
    data["Identify"] = [IDENTIFY[i] for i in rng.integers(0, len(IDENTIFY), size=n)]
    data["SHA1"] = [f"{rng.integers(0, 2**63):040x}" for _ in range(n)]
    data["FirstSeenDate"] = [f"{2013 + int(i)}-0{1 + int(i)}-15" for i in rng.integers(0, 6, n)]
    df = pd.DataFrame(data)
    return df[[c.name for c in COLUMNS]]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return df.loc[:, list(INPUT_COLUMNS)], df[LABEL].to_numpy()
