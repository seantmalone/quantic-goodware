"""Download the pinned dataset archive, verify its SHA-256 and unpack it to data/raw/.

Idempotent: a verified archive is not downloaded again, and a verified CSV is not re-extracted.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from goodware.data.source import (
    CSV_NAME,
    CSV_SHA256,
    RAW_CSV,
    RAW_DIR,
    RAW_ZIP,
    ZIP_SHA256,
    ZIP_URL,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_verified(path: Path, expected: str) -> bool:
    return path.is_file() and sha256(path) == expected


def download() -> None:
    print(f"downloading {ZIP_URL}")
    with tempfile.NamedTemporaryFile(dir=RAW_DIR, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(ZIP_URL, timeout=120) as resp:  # noqa: S310 (fixed https URL)
            shutil.copyfileobj(resp, tmp)
    got = sha256(tmp_path)
    if got != ZIP_SHA256:
        tmp_path.unlink()
        sys.exit(f"archive checksum mismatch: expected {ZIP_SHA256}, got {got}")
    tmp_path.replace(RAW_ZIP)


def extract() -> None:
    with zipfile.ZipFile(RAW_ZIP) as zf:
        if zf.namelist() != [CSV_NAME]:
            sys.exit(f"unexpected archive contents: {zf.namelist()}")
        tmp_path = RAW_CSV.with_suffix(".part")
        with zf.open(CSV_NAME) as src, tmp_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    got = sha256(tmp_path)
    if got != CSV_SHA256:
        tmp_path.unlink()
        sys.exit(f"CSV checksum mismatch: expected {CSV_SHA256}, got {got}")
    tmp_path.replace(RAW_CSV)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if is_verified(RAW_ZIP, ZIP_SHA256):
        print(f"{RAW_ZIP.name}: present, checksum OK")
    else:
        download()
        print(f"{RAW_ZIP.name}: downloaded, checksum OK")
    if is_verified(RAW_CSV, CSV_SHA256):
        print(f"{RAW_CSV.name}: present, checksum OK")
    else:
        extract()
        print(f"{RAW_CSV.name}: extracted, checksum OK")


if __name__ == "__main__":
    main()
