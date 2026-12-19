"""Where the dataset comes from and how it is identified.

Ceschin et al., "The Need for Speed: An Analysis of Brazilian Malware Classifiers",
IEEE Security & Privacy, 2018. Repository: github.com/fabriciojoc/brazilian-malware-dataset
(no licence stated). The repository commit is pinned so the download cannot change silently.
"""

from pathlib import Path

REPO = "fabriciojoc/brazilian-malware-dataset"
COMMIT = "9f0d8a65a42a87eb0944a67fecc03934bace2d20"
ZIP_NAME = "brazilian-malware.zip"
CSV_NAME = "brazilian-malware.csv"
ZIP_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{ZIP_NAME}"

ZIP_SHA256 = "657136309532868b78b646b14716013d5c36681f5d4bd008536523c1912ea7b7"
CSV_SHA256 = "d13e54cf1970ffedbf1043196c135da3187c90a82e397f681d843ed320249242"

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_ZIP = RAW_DIR / ZIP_NAME
RAW_CSV = RAW_DIR / CSV_NAME
DEV_CSV = DATA_DIR / "dev.csv"
HOLDOUT_CSV = DATA_DIR / "holdout.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
