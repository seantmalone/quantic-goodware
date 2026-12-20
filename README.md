# Goodware: malware classifier and AI agent

A machine-learning model that classifies Windows PE (Portable Executable) files as malware or goodware from static header features, and a Flask chat app whose AI agent (Claude Sonnet 5.5) runs that model through tools: classify one record, classify a CSV batch, or evaluate a labeled CSV and then make a prediction only if the accuracy meets a minimum.

**Live app: [https://goodware-agent.onrender.com/?access=IpdTNF28U2K5fza2_-EqG1CMhsv7aSH9u6RxgvCImxU](https://goodware-agent.onrender.com/?access=IpdTNF28U2K5fza2_-EqG1CMhsv7aSH9u6RxgvCImxU)**

The first request can take up to about a minute while the free host wakes up. The access token in the link is shared for grading and is rotated afterwards; no API keys or provider credentials are in the repository.

**Demo video: to be added** (the narrated video is recorded last; its link goes here). <!-- PENDING:video_link -->

Solo submission for the Quantic "Machine Learning and AI Agent Project" (brief: [docs/project-requirements.pdf](docs/project-requirements.pdf)). Source: [github.com/seantmalone/quantic-goodware](https://github.com/seantmalone/quantic-goodware) (public).

## The app in three screenshots

![Conditional task: the activity record shows evaluate_labeled at step 1 and predict_record at step 2](docs/screenshots/04b-conditional-met-steps.png)

Evaluate, then predict: accuracy met the 98% minimum, so the agent ran `evaluate_labeled` (step 1) and then `predict_record` (step 2).

![Conditional task withheld: minimum 99% not met, no prediction made](docs/screenshots/05-conditional-withheld.png)

The same task with a 99% minimum: accuracy was 98.20%, so the agent made no prediction, said why, and called only `evaluate_labeled`.

![Batch with invalid rows: 14 malware, 11 goodware, 5 invalid rows with reasons](docs/screenshots/06-invalid-rows.png)

A 30-row batch: 14 predicted malware, 11 goodware, and 5 invalid rows listed with the reason each was rejected.

More screenshots are listed under [Screenshots](#screenshots).

## Results at a glance

AUC is the area under the ROC curve, computed from the malware-class score; CV is cross-validation.

| | Value |
|---|---|
| Models compared | Logistic Regression, Decision Tree, Random Forest, PyTorch MLP (baselines); XGBoost, LightGBM, CatBoost (additional) |
| Protocol | Group-aware stratified 20% hold-out (by `SHA1`), then 10-fold `StratifiedGroupKFold` on the 80% development set |
| Selected model | XGBoost, CV AUC 0.99720 ± 0.00119, CV accuracy 0.97564 ± 0.01001 (statistically tied with LightGBM; see [selection](evaluation-and-design.md#6-model-selection)) |
| Hold-out (10,037 rows, scored once) | AUC **0.99742**, accuracy **0.97669**; TN 4177, FP 47, FN 187, TP 5626 |
| Model version | `goodware-xgboost-2026.12.19-c8f5146d`, threshold 0.5 |
| Agent evaluation | Ten scenarios run against the deployed agent with the real AI model: 10/10 scenarios and 91/91 checks passed ([agent-evaluation.md](agent-evaluation.md)) |

## Documents

| Document | Contents |
|---|---|
| [evaluation-and-design.md](evaluation-and-design.md) | Data preparation, CV results for all seven models, selection, hold-out metrics, agent and app design, tool schemas, AI model choice, limitations |
| [agent-evaluation.md](agent-evaluation.md) | The ten live agent scenarios: expected and actual outcomes, tool calls, numerical checks |
| [deployed.md](deployed.md) | Live URL, start-up delay, limits, what to try |
| [docs/evidence/ci-gate.md](docs/evidence/ci-gate.md) | CI runs showing that failing commits were not deployed |
| [ai-tooling.md](ai-tooling.md) | How AI coding tools were used |
| [docs/demo-script.md](docs/demo-script.md) | Script and checklist for the narrated video |
| [samples/README.md](samples/README.md) | Sample records and CSVs |

## For graders

Where each requirement of the brief is met. "E&D" is [evaluation-and-design.md](evaluation-and-design.md).

| Brief requirement | Where it is satisfied | How to check |
|---|---|---|
| Confirm dataset, target and class mapping; AUC primary, accuracy secondary | E&D §1; `src/goodware/data/schema.py` | `reports/split.json`, `models/production.json → class_names` |
| 20% stratified hold-out before any preprocessing | E&D §2.1; `scripts/split.py` | `make data`; `reports/split.json` (`groups_in_both_parts: 0`) |
| Python, scikit-learn, PyTorch, virtual environment, pinned dependencies | `pyproject.toml`, `requirements.txt` (runtime), `requirements-train.txt`, `requirements-dev.txt` | `make setup` |
| `train.py` / `eval.py`, seeds recorded | [train.py](train.py), [eval.py](eval.py); seed 42 everywhere | `make train`, `make eval`; seeds in `reports/selection.json` |
| Dataset version, feature schema, label mapping, reproduction steps | E&D §1, §8; [Reproducing the ML results](#reproducing-the-ml-results) | `reports/split.json`, `models/production.json` |
| Data analysis: distributions, missing values, imbalance, duplicates, leakage | E&D §2.2–2.4; `scripts/eda.py` | `reports/eda.json`, `reports/figures/` |
| Duplicates and related records kept apart | E&D §2.1, §3 (groups = `SHA1`) | `reports/split.json`, `reports/cv_results.json → protocol.cv` |
| Learned transformations fitted on training folds only; feature-set exploration justified | E&D §3, §4; `src/goodware/ml/features.py` | `reports/cv_results.json → feature_set_exploration` |
| Stratified 10-fold CV; search strategy and scope | E&D §3, §5.2 | `reports/cv_results.json → models.*.search` |
| AUC from malware-class probabilities | E&D §1, §3 | `reports/cv_results.json → protocol.scoring` |
| Four baselines plus three additional models (XGBoost, LightGBM, CatBoost) | E&D §5.1 | `reports/cv_results.json → table` |
| CV AUC and accuracy mean ± SD for every model; hyperparameters | E&D §5.1, §5.2 | same |
| Selection by CV AUC, ties by accuracy and production cost; frozen before testing | E&D §6 (including the rule revision and commit order) | `reports/selection.json`; `git log` |
| Refit on full training set; one hold-out evaluation; AUC, accuracy, labeled confusion matrix | E&D §7 | `reports/holdout.json` |
| Production artifact with preprocessing, schema, version, threshold | E&D §8; `models/production.joblib`, `models/production.json` | `make parity` → `reports/parity.json` |
| One agent; three tools (plus `get_result` for follow-ups) | E&D §9.4; `src/goodware/tools/registry.py` | Live app; `tests/test_agent_loop.py` |
| Single record: validated against schema, `Label` excluded, pre-filled example | E&D §9.4; `samples/malware_example.json`, `samples/goodware_example.json` | "Try it" buttons, "Paste a record" |
| Batch: server-side file reference, row ids, per-row view and download, invalid rows reported | E&D §9.4, §10.3 | `/results/<id>` and `.csv`; `samples/batch_with_invalid_rows.csv` |
| Labeled evaluation: AUC, accuracy, confusion matrix; missing labels; single class | E&D §9.4 | `samples/unlabeled_for_eval.csv`, `samples/labeled_single_class.csv` |
| Conditional evaluate-then-predict, decided from the tool's accuracy | E&D §9.5 | [deployed.md](deployed.md#3-labeled-evaluation-with-conditional-prediction); agent evaluation scenarios 3, 4 and 10 |
| Follow-up questions on stored results | E&D §9.4 (`get_result`) | agent evaluation scenario 5 |
| Counts and metrics in code; no CSV sent to the AI model | E&D §9.1, §9.4; `src/goodware/agent/prompt.py` | activity record in the UI |
| FP/FN explained correctly; scores not called calibrated; no invented explanations | E&D §9.4; system prompt in `src/goodware/agent/prompt.py` | |
| Activity record of tools called | E&D §9.3 | shown under every answer |
| Flask app with chat and CSV upload | E&D §10.1; `src/goodware/web/` | [Quick start](#quick-start) |
| Hosted on a free tier with a public URL; limitations documented | [deployed.md](deployed.md); E&D §13 | live link at the top of this page; [screenshots](#the-app-in-three-screenshots) |
| No personal API key needed; secrets server-side only | E&D §10.2; [.env.example](.env.example) | |
| Upload type, schema and size validation; uploaded content is data; agent limited to project tools | E&D §10.2, §10.3 | `tests/test_validation.py`, `tests/test_web_api.py` |
| Request, upload and tool-call limits; timeouts; session isolation | E&D §9.7, §10.2, §10.3 | `tests/test_agent_loop.py`, `tests/test_web_access.py` |
| `/health`; logging without credentials; model loading and start-up | E&D §8, §10.1, §10.2 | `GET /health` |
| Gated CI/CD; hosting auto-deploy off; post-deployment smoke test | E&D §12; `.github/workflows/ci.yml`, `render.yaml` | [docs/evidence/ci-gate.md](docs/evidence/ci-gate.md): a failing test commit had `docker`, `deploy` and `smoke` skipped and the live `/health` kept the previous commit |
| Unit, integration, agent and required-case tests | E&D §12; `tests/` | `make test` |
| Agent evaluation with the real AI model, at least eight scenarios | [agent-evaluation.md](agent-evaluation.md): ten scenarios, 10/10 scenarios and 91/91 checks passed on the deployed build | `reports/agent_eval.json` |
| README, `deployed.md`, `evaluation-and-design.md`, `agent-evaluation.md`, `ai-tooling.md`, env template, sample CSVs, model artifact | this repository | |
| Narrated 8–10 minute video | [docs/demo-script.md](docs/demo-script.md) (checklist of every narration item) | video link above (to be added) |

## Quick start

Requires Python 3.12, `make`, and Docker for the container targets. Developed on macOS (arm64); the service runs on Linux x86_64.

```sh
make setup              # .venv with the pinned dev requirements (includes training libraries and CPU PyTorch)
cp .env.example .env    # then edit; .env is git-ignored
make run                # http://127.0.0.1:8000 (Flask debug server, loads .env)
```

- **With an AI-model key** (`ANTHROPIC_API_KEY` in `.env`): all three agent tasks work locally as in production.
- **Without a key**: the app starts and shows a banner; chat messages return an "AI model is not configured" error. The model is still reachable through `POST /api/predict`, the result pages and `/health`. Batch and labeled evaluation go through the agent, so they need the key.
- `make run` sets `FLASK_DEBUG=1`, which skips the production start-up checks. With `APP_ACCESS_TOKEN` empty the access gate is off (allowed only in debug); set it to try the gate locally.

### Production image

```sh
make docker             # build the image, run it with a 512 MB limit, check /health, the gate and a prediction
docker build -t goodware .
docker run --rm -p 8000:8000 -e APP_ACCESS_TOKEN="$TOKEN" -e SECRET_KEY="$SECRET" \
  -e ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" goodware
# open http://localhost:8000/?access=$TOKEN
```

In production mode the app refuses to start without `APP_ACCESS_TOKEN` and `SECRET_KEY`, or if `models/production.joblib` does not match the SHA-256 recorded in `models/production.json`. It is served by `gunicorn -c gunicorn.conf.py wsgi:app` (one worker, 8 threads).

### Make targets

| Target | What it does |
|---|---|
| `make setup` | Create `.venv`, install `requirements-dev.txt` and the package |
| `make lint` / `make format` | ruff check and format check / apply fixes |
| `make test` | pytest, whole suite |
| `make cov` | pytest with the 87% coverage floor (what CI runs) |
| `make ci` | `lint` then `cov` |
| `make run` | Local debug server on port 8000 |
| `make data` | Download the pinned dataset, verify checksums, write the hold-out split |
| `make eda` | Data analysis on the development set → `reports/eda.json`, `reports/figures/` |
| `make train` | Model development (about 12 hours) → `reports/cv_results.json`, `reports/selection.json` |
| `make eval` | Refit the frozen selection, score the hold-out once → `reports/holdout.json`, `models/production.*` |
| `make reproduce` | `data`, `eda`, `train`, then `eval.py --force` |
| `make parity` | Score the committed artifact in `python:3.12-slim` (linux/amd64) → `reports/parity.json` |
| `make samples` | Rebuild `samples/` from the hold-out with the production model |
| `make docker` | Build the production image and run the container check |
| `make lock` | Regenerate the pinned requirements from `pyproject.toml` |

## Reproducing the ML results

```sh
make setup
make data        # downloads and verifies the dataset, writes data/dev.csv and data/holdout.csv
make eda         # reports/eda.json (development set only)
make train       # about 12 hours on an Apple M1 Max (10 cores); resumable
make eval        # refuses to overwrite reports/holdout.json; use EVAL_ARGS=--force to re-score
make parity      # needs Docker
git diff reports/ models/   # shows whether the committed results reproduced
```

`make reproduce` runs the first four steps in one go.

- **Caching**: `train.py` caches each step under `reports/cv/` (git-ignored) and resumes; a fresh clone runs everything. The committed run took 42,119.6 s in total; per-step times are in `reports/cv_results.json → wall_clock`.
- **Seeds**: 42 for the split, folds, searches and models (43 for the Random Forest extension's sampler). Fits are single-threaded, and repeated fits reproduced their scores exactly on the same machine and library versions. Latency and memory figures depend on the machine.
- **`eval.py` never chooses a model**: it re-scores the frozen selection in `reports/selection.json`, so `make eval` alone re-measures nothing.
- **The tie-break can differ on another machine**: `make reproduce` (and `make train`) re-measures latency and memory before selecting. XGBoost and LightGBM are tied on CV AUC and accuracy and are separated only by these production costs (E&D §6.2, §6.4), so `reports/selection.json` could change.
- **Library versions** used for training are in `models/production.json → library_versions`.

### Dataset

| Item | Value |
|---|---|
| Source | `brazilian-malware.zip` from [github.com/fabriciojoc/brazilian-malware-dataset](https://github.com/fabriciojoc/brazilian-malware-dataset), pinned to commit `9f0d8a65a42a87eb0944a67fecc03934bace2d20` |
| Archive SHA-256 | `657136309532868b78b646b14716013d5c36681f5d4bd008536523c1912ea7b7` |
| CSV SHA-256 | `d13e54cf1970ffedbf1043196c135da3187c90a82e397f681d843ed320249242` |
| Size | 50,181 rows, 27 input columns plus `Label` (0 goodware, 1 malware) |
| Split | development 40,144 rows, hold-out 10,037 rows |
| Citation | Ceschin et al., "The Need for Speed: An Analysis of Brazilian Malware Classifiers", IEEE Security & Privacy, 2018 |
| Licence | None stated in the dataset repository. The data is downloaded by `make data`, not redistributed here; the files in `samples/` are small extracts of feature records for demonstration. |

`scripts/fetch_data.py` stops if either checksum differs.

## Sample requests

### In the browser

1. Open the app (the link at the top, or `http://127.0.0.1:8000` locally).
2. In **Try it**, click a preset: it fills in the message and attaches the matching sample file. Press **Send**.
3. Read the reply and the activity record under it (tool, arguments, status, key results). Open the result link for the per-row table and CSV download.
4. Ask a follow-up, for example "How many false negatives were there, and which rows?".

To type your own record, use **Paste a record**. To use your own data, use **Attach CSV** (the 27 input columns; add `Label` for evaluation). Sample files are listed in [samples/README.md](samples/README.md).

### With curl

`$BASE` is the app's base URL and `$TOKEN` the access token (not needed locally when the gate is off). The session lives in a cookie, so keep a cookie jar between calls.

```sh
BASE=http://127.0.0.1:8000
AUTH="Authorization: Bearer $TOKEN"
JAR=$(mktemp)

# Health (open)
curl -s "$BASE/health"

# Direct model call (no AI model): built-in example, or a full record
curl -s -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"record_ref": "example:malware_example"}' "$BASE/api/predict"
curl -s -H "$AUTH" -H 'Content-Type: application/json' \
  -d @samples/goodware_example.json "$BASE/api/predict"

# Upload a CSV into the session; the reply has its file_id
curl -s -c "$JAR" -b "$JAR" -H "$AUTH" -F file=@samples/labeled_eval.csv "$BASE/api/upload"

# One agent turn with that file attached (needs the AI-model key on the server)
curl -s -c "$JAR" -b "$JAR" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"message": "Evaluate the model on the attached file. If accuracy is at least 98%, classify example:malware_example; otherwise do not and tell me why.", "attachments": ["<file_id>"]}' \
  "$BASE/api/chat"

# Per-row results of a tool call (result_id from the turn's activity record)
curl -s -b "$JAR" -H "$AUTH" "$BASE/results/<result_id>.csv"
```

The chat reply is JSON with `reply`, `status` (`ok`, `tool_error`, `limit_reached`, `model_error` or `capped`), `activity` (one entry per tool call with arguments, status, duration, `result_id` and key results), `results`, and `notices` written by the app.

## Environment variables

Template: [.env.example](.env.example) (no secrets). Blank values count as unset.

| Variable | Default | Used by | Purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | unset | app | AI-model key; without it chat reports that the model is not configured |
| `LLM_MODEL` | `claude-sonnet-5-5` | app | Agent model id |
| `LLM_EFFORT` | `medium` | app | Effort level (`low`, `medium`, `high`, `xhigh`, `max`) |
| `LLM_MAX_TOKENS` | 16000 | app | Output tokens per model call |
| `LLM_TIMEOUT_SECONDS` | 45 | app | Timeout per model request |
| `LLM_MAX_RETRIES` | 1 | app | SDK retries per model request |
| `AGENT_MAX_TOOL_CALLS` | 8 | app | Tool calls per user message |
| `AGENT_DAILY_CALL_CAP` | 400 | app | AI-model calls per UTC day, whole app |
| `AGENT_TURN_TIMEOUT_SECONDS` | 120 | app | Time limit for one user message |
| `AGENT_MAX_HISTORY_MESSAGES` | 60 | app | History kept per session before trimming |
| `APP_ACCESS_TOKEN` | unset | app | Shared access token; required in production |
| `SECRET_KEY` | random per process (debug only) | app | Signs session and access cookies; required in production |
| `ADMIN_TOKEN` | unset | app | Enables the fault-injection route (`X-Admin-Token`); unset = route answers 404 |
| `DATA_DIR` | new temp dir (`/tmp/goodware` in the image) | app | Uploads, results, history, daily counter |
| `SAMPLES_DIR` / `EXAMPLES_DIR` | `samples/` | app | Bundled samples and example records |
| `SESSION_TTL_SECONDS` | 21600 | app | Idle time before a session is deleted |
| `SESSION_SWEEP_SECONDS` | 600 | app | How often expired sessions are swept |
| `MAX_MESSAGE_CHARS` | 8000 | app | Chat message length |
| `UPLOAD_MAX_BYTES` | 20 MB | app | Upload size cap |
| `UPLOAD_MAX_ROWS` | 10000 | app | Rows per upload |
| `RATE_CHAT_PER_MIN` / `RATE_CHAT_IP_PER_MIN` | 10 / 30 | app | Chat rate per session / per IP |
| `RATE_UPLOAD_PER_MIN` / `RATE_UPLOAD_IP_PER_MIN` | 20 / 60 | app | Upload and prediction rate per session / per IP |
| `TRUST_PROXY_HOPS` | 0 (1 in the image) | app | Reverse proxies whose `X-Forwarded-*` headers are trusted |
| `GIT_SHA` | `RENDER_GIT_COMMIT`, else `dev` | app | Commit reported by `/health` |
| `KEEP_ALIVE_URL` | unset | app | Public `/health` URL to self-ping every 10 minutes |
| `FLASK_DEBUG` | unset | app | `1` = local development without production checks; never set in production |
| `PORT` / `GUNICORN_THREADS` | 8000 / 8 | gunicorn | Listen port / threads |
| `RENDER_API_KEY`, `RENDER_OWNER_ID` | | deploy scripts | Render API access and workspace for `scripts/provision_render.py` |
| `RENDER_SERVICE_ID`, `DEPLOY_URL` | | CI deploy and smoke | Service to deploy and its public URL (GitHub secrets or variables) |

## Tests and CI/CD

```sh
make test       # whole suite, no network, no AI-model calls (scripted model)
make ci         # lint + tests with the coverage floor, as CI does
.venv/bin/python scripts/check_docs.py   # numbers in these documents against reports/*.json
.venv/bin/python scripts/render_agent_eval.py   # regenerate the results table in agent-evaluation.md
```

The suite has unit, integration (Flask test client), agent (scripted model) and required-case tests (malformed and missing features, missing labels, single-class file, tool failure). The full breakdown is in E&D §12.

GitHub Actions (`.github/workflows/ci.yml`) runs **lint → test → docker → deploy → smoke**:

| Job | What it does |
|---|---|
| `lint` | ruff and gitleaks |
| `test` | `make cov` |
| `docker` | Build the production image, run it with 512 MB, check `/health`, the access gate and one prediction |
| `deploy` | Only on a push to `main`, and only if `lint`, `test` and `docker` passed for that commit. Deploys that exact commit through the Render API and waits until `/health` reports it |
| `smoke` | Checks `/health` (commit and model version), that the gate refuses an unauthenticated request, and one authenticated prediction; writes the outcome to the run summary |

Render's auto-deploy is off (`render.yaml`, enforced by `scripts/provision_render.py`), so a commit that fails any check cannot reach the live service. Documentation-only changes do not trigger the workflow.

## Repository layout

```text
train.py, eval.py              model development and the single hold-out evaluation
scripts/                       data fetch/split/EDA, artifact parity, sample builder, Render
                               provisioning/deploy/smoke, container check, memory soak, live agent
                               evaluation and its results table, docs check
src/goodware/data/             schema, CSV and record validation, split
src/goodware/ml/               feature pipelines, model registry, PyTorch MLP, CV search, metrics, artifact
src/goodware/tools/            the four tools, dispatcher and schemas, session store, metrics, memory guard
src/goodware/agent/            agent loop, system prompt, Anthropic client wrapper, limits, history
src/goodware/web/              Flask app, routes, access gate, rate limiter, templates, static files
tests/                         pytest suite
models/                        production.joblib and production.json (committed)
reports/                       split, EDA, CV results, selection, hold-out, parity, memory soak,
                               live agent evaluation (committed)
samples/                       example records and sample CSVs
docs/                          project brief, design spec, demo script, CI gate evidence
                               (docs/evidence/), screenshots (docs/screenshots/)
Dockerfile, gunicorn.conf.py, wsgi.py, render.yaml, .github/workflows/ci.yml
```

## Screenshots

Taken from the deployed app (build `2186e85`) on 2026-12-19, using the **Try it** buttons and the prompts in [docs/demo-script.md](docs/demo-script.md). Three are shown [at the top](#the-app-in-three-screenshots); the rest:

| Screenshot | What it shows |
|---|---|
| [Access page](docs/screenshots/01-access-page.png) | The bare URL without the token: "Access key required" |
| [Single prediction](docs/screenshots/02-single-prediction-activity.png) | `predict_record` on `example:malware_example`: reply, prediction card and the activity record (arguments, step, status, key results) |
| [Batch follow-up](docs/screenshots/03-batch-with-follow-up.png) | After a 200-row batch, "List the first 10 rows predicted malware." answered from the stored result with `get_result` |
| [Conditional: evaluation](docs/screenshots/04a-conditional-met-evaluation-card.png) | Labeled evaluation card (accuracy 98.20%, AUC, confusion matrix, minimum 98% met) and the prediction that followed |
| [Result page](docs/screenshots/07-results-page.png) | `/results/<id>` for the batch: counts, filters, per-row table, CSV download |

## Limitations

Full list in E&D §13. In short:

- The data comes from one collection effort, so performance on other software is unknown.
- The threshold is the untuned 0.5, and scores are uncalibrated.
- XGBoost and LightGBM are statistically tied; the choice between them rests on a small latency difference.
- There is no explanation tool, so the agent cannot say why a record was classified as it was.
- The free-tier service loses sessions on restart and may need up to about a minute to wake.
- One worker processes large files one at a time to stay inside 512 MB (measured peak 382.5 MiB with near-limit uploads, [`reports/memory_soak.json`](reports/memory_soak.json)).

A prediction is a model assessment of static features. It does not establish that software is safe to run.
