PYTHON ?= python3.12
VENV := .venv
BIN := $(VENV)/bin
PY := $(BIN)/python
KEEP_AWAKE := $(shell command -v caffeinate >/dev/null 2>&1 && echo caffeinate -i)
TORCH_INDEX := https://download.pytorch.org/whl/cpu
COMPILE := $(BIN)/uv pip compile pyproject.toml --universal --python-version 3.12 --quiet

.PHONY: setup lint format test ci lock data eda train eval reproduce parity

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install --no-deps -e .

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:
	$(BIN)/pytest

ci: lint test

# Regenerate the exact pins from pyproject.toml (valid for macOS arm64 and Linux x86_64).
# The PyTorch CPU index line is prepended so plain `pip install -r` finds torch==X+cpu on Linux.
lock:
	$(COMPILE) -o requirements.txt
	$(COMPILE) --extra train --torch-backend cpu -o requirements-train.txt
	$(COMPILE) --extra train --extra dev --torch-backend cpu -o requirements-dev.txt
	for f in requirements-train.txt requirements-dev.txt; do \
		printf -- '--extra-index-url $(TORCH_INDEX)\n' | cat - $$f > $$f.tmp && mv $$f.tmp $$f; \
	done

data:
	$(PY) scripts/fetch_data.py
	$(PY) scripts/split.py

eda:
	$(PY) scripts/eda.py

# Model development on data/dev.csv: feature-set exploration, seven searches, FirstSeenDate
# comparison, selection -> reports/cv_results.json + reports/selection.json. Resumes from
# reports/cv/*.json; TRAIN_ARGS=--fresh recomputes. About 12 hours on an M1 Max (10 cores).
train:
	$(KEEP_AWAKE) $(PY) train.py $(TRAIN_ARGS)

# Refit the frozen selection on data/dev.csv, score data/holdout.csv once, write
# reports/holdout.json and models/production.{joblib,json}. Refuses to overwrite an existing
# hold-out report unless EVAL_ARGS=--force.
eval:
	$(PY) eval.py $(EVAL_ARGS)

# Whole study from a fresh clone. eval runs with --force because the committed
# reports/holdout.json is being regenerated with the same frozen selection: `git diff reports/`
# then shows whether the results reproduced.
reproduce: data eda train
	$(PY) eval.py --force

# Load the committed artifact in python:3.12-slim (linux/amd64) with only requirements.txt and
# reproduce the hold-out metrics.
parity:
	$(PY) scripts/check_artifact_parity.py
