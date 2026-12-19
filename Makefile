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

ci: lint cov

# ==== P6: coverage gate, local server, samples, container check (deployment) ============
# Kept in one block so it merges cleanly with the training targets further down.
.PHONY: cov run samples docker

# Minimum line coverage of the goodware package; CI's test job runs this same target.
COV_FLOOR ?= 87
PORT ?= 8000

# One pytest process: the whole suite with the coverage floor.
cov:
	$(BIN)/pytest --cov=goodware --cov-report=term-missing:skip-covered --cov-fail-under=$(COV_FLOOR)

# Local development server (debug mode, no production checks). Loads .env if present; the
# production model in models/ must exist.
run:
	set -a; [ ! -f .env ] || . ./.env; set +a; \
	FLASK_DEBUG=1 $(BIN)/flask --app wsgi:app run --port $(PORT)

# Rebuild samples/ from the hold-out set with the production model (see the script's notes).
samples:
	$(PY) scripts/make_samples.py

# Build the production image and check the running container exactly as CI does:
# 512 MB limit, /health, the access gate, one prediction. TARGET=fake uses FakeModel.
docker:
	PYTHON=$(PY) scripts/docker_check.sh
# ==== end P6 block ======================================================================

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
