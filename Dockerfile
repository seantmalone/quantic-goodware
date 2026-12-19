# Production image for the goodware web app (Render free tier: 512 MB RAM, ephemeral disk).
# MALLOC_ARENA_MAX=2: glibc otherwise gives each gunicorn thread its own heap arena, and each
# arena keeps the high-water mark of the largest upload it once parsed (src/goodware/tools/memory.py).
#
#   docker build -t goodware .                   # default target: the real production model
#   docker build --target fake -t goodware:fake . # FakeModel, for checking the container
#                                                 # before models/ and samples/ exist
#
# Runtime dependencies only (requirements.txt): no training or development packages, no PyTorch.
# Layers are ordered from least to most frequently changed so a code-only change rebuilds
# just the last COPY.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HOME=/home/app \
    DATA_DIR=/tmp/goodware \
    TRUST_PROXY_HOPS=1 \
    PORT=8000 \
    MALLOC_ARENA_MAX=2

# libgomp1: OpenMP runtime needed by the gradient-boosting libraries (LightGBM, XGBoost).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --home-dir /home/app --uid 10001 --shell /usr/sbin/nologin app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY gunicorn.conf.py wsgi.py ./

EXPOSE 8000

# --- test target: the app with goodware.tools.fakes.FakeModel (never the default) ----------
FROM base AS fake
COPY src/ src/
COPY docker/fake_wsgi.py ./
RUN python -m compileall -q src fake_wsgi.py
USER app
CMD ["gunicorn", "-c", "gunicorn.conf.py", "fake_wsgi:app"]

# --- default target: the production model and the bundled samples -------------------------
# The app is run from source (PYTHONPATH=/app/src), so goodware's repository root resolves
# to /app and the model loader finds /app/models/production.{joblib,json}; templates and
# static files sit beside the package. A missing or corrupt model stops startup.
FROM base AS production
COPY models/ models/
COPY samples/ samples/
COPY src/ src/
RUN python -m compileall -q src
USER app
CMD ["gunicorn", "-c", "gunicorn.conf.py", "wsgi:app"]
