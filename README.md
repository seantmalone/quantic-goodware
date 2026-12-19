# Goodware

Machine-learning classification of Windows PE files as malware or goodware from static header
features (the Brazilian malware dataset of Ceschin et al., IEEE S&P 2018), to be served through a
Flask chat application whose agent calls the trained model through tools. This repository is
under construction: so far it contains the project skeleton, the dataset download, the
group-aware hold-out split and the exploratory data analysis.

## Setup

Requires Python 3.12 and `make`.

```sh
make setup   # creates .venv and installs the pinned dev requirements and the package
make ci      # ruff lint and format check, then pytest
```

## Data

```sh
make data    # downloads the pinned dataset archive, checks its SHA-256, writes data/dev.csv
             # and data/holdout.csv (20% group-aware stratified hold-out) and reports/split.json
make eda     # analyses data/dev.csv only; writes reports/eda.json and reports/figures/*.png
```

The dataset is downloaded, not committed. Dependencies are declared in `pyproject.toml` and
pinned in `requirements*.txt` by `make lock`.
