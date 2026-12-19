#!/usr/bin/env bash
# Build the image and check the container the way Render runs it: 512 MB memory limit, PORT
# set by the host, production mode (access token and secret key required). Then run
# scripts/smoke_deployed.py against it: /health (status, commit, model version), the access
# gate (401 without a token) and, for the production image, one prediction of the bundled
# example record. Used by `make docker` and by the `docker` job in .github/workflows/ci.yml.
#
# Environment (all optional):
#   TARGET      production (default, the real model) or fake (FakeModel, no samples needed)
#   IMAGE       image tag (default goodware:<TARGET>)
#   PLATFORM    e.g. linux/amd64 (default: the Docker host's platform)
#   SKIP_BUILD  1 = use an image that was already built (CI builds it with layer caching)
#   GIT_SHA     commit /health must report (default: git rev-parse HEAD)
#   HOST_PORT   local port (default 8000)
#   PYTHON      interpreter for the smoke test (default python3; standard library only)
set -euo pipefail

TARGET=${TARGET:-production}
IMAGE=${IMAGE:-goodware:$TARGET}
HOST_PORT=${HOST_PORT:-8000}
PYTHON=${PYTHON:-python3}
GIT_SHA=${GIT_SHA:-$(git rev-parse HEAD 2>/dev/null || echo dev)}
platform=()
if [[ -n "${PLATFORM:-}" ]]; then platform=(--platform "$PLATFORM"); fi

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  docker build "${platform[@]}" --target "$TARGET" -t "$IMAGE" .
fi

# Throwaway credentials for this container only; passed by name so they stay off the
# command line.
APP_ACCESS_TOKEN=$("$PYTHON" -c 'import secrets; print(secrets.token_urlsafe(24))')
SECRET_KEY=$("$PYTHON" -c 'import secrets; print(secrets.token_hex(32))')
export APP_ACCESS_TOKEN SECRET_KEY GIT_SHA

name="goodware-check-$$"
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker run -d --name "$name" "${platform[@]}" --memory 512m --memory-swap 512m \
  -p "127.0.0.1:${HOST_PORT}:10000" -e PORT=10000 \
  -e GIT_SHA -e APP_ACCESS_TOKEN -e SECRET_KEY "$IMAGE" >/dev/null

predict=--require-predict
if [[ "$TARGET" == "fake" ]]; then predict=--skip-predict; fi  # no samples in the fake image

if ! "$PYTHON" scripts/smoke_deployed.py --url "http://127.0.0.1:${HOST_PORT}" \
  --expect-commit "$GIT_SHA" --wait 120 --title "Container check ($TARGET image)" "$predict"; then
  echo "--- container log (last 60 lines) ---"
  docker logs --tail 60 "$name" 2>&1
  exit 1
fi

sleep 3  # let start-up settle before reading memory
size=$(docker image inspect -f '{{.Size}}' "$IMAGE")
echo "image $IMAGE: $((size / 1024 / 1024)) MB (size reported by docker image inspect)"
docker stats --no-stream --format "container memory after start-up: {{.MemUsage}}" "$name"
