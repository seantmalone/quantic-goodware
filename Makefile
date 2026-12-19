PYTHON ?= python3.12
VENV := .venv
BIN := $(VENV)/bin
PY := $(BIN)/python
TORCH_INDEX := https://download.pytorch.org/whl/cpu
COMPILE := $(BIN)/uv pip compile pyproject.toml --universal --python-version 3.12 --quiet

.PHONY: setup lint format test ci lock data eda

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
