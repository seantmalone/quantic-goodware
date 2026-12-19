# Goodware: design spec

Date: 2026-12-18. Source of requirements: `docs/project-requirements.pdf` (the markdown copy beside it is for reference). Target: rubric score 5.

This spec is deliberately short. The first mosaic spec was over-engineered and had to be cut back; anything not listed here is out of scope unless the brief requires it.

## 1. What is being built

1. A reproducible ML study: seven models compared with stratified, group-aware 10-fold cross-validation on a development set, one frozen production pipeline scored once on a held-out 20%.
2. A Flask chat application whose agent (Claude Sonnet 5.5) calls that pipeline through tools to classify one record, classify a CSV, and evaluate a labeled CSV with a conditional follow-on prediction.
3. A gated deployment: GitHub Actions runs the tests, and only a green commit is deployed to Render, followed by a smoke test.
4. The evidence the rubric asks for: five markdown deliverables, sample CSVs, a live nine-scenario agent evaluation, and a demo script.

## 2. Decisions already made

| Topic | Decision |
|---|---|
| Team | Solo |
| Repo | `seantmalone/quantic-goodware`, private until submission prep |
| Grader invite | Submission-prep task; not done until Sean says so |
| Agent model | `claude-sonnet-5-5` via the Anthropic API; model id is an environment variable |
| Spend | $50 ceiling; app enforces a daily call cap; key lives only in `.env`, GitHub secrets and Render env |
| Access | Shared access token carried in the link (`?access=`), swapped for an HttpOnly cookie; `/health` stays open |
| Hosting | Render free tier, same workspace as mosaic (now suspended), Docker, auto-deploy off |
| `FirstSeenDate` | Excluded from the model; one comparison run with it included is reported |
| `SHA1` | Not a feature; used as the group key and the stable row identifier |
| Delegation | Fable orchestrates, evaluates and decides; Opus implements; Sonnet/Haiku run routine jobs |
| Process | Lean: this spec, nine phases, one review per phase, one grading pass with one fix round |

Confirmed by Sean on 2026-12-18: commits go straight to `main`; I may set GitHub secrets, create the Render service and deploy without asking each time; the app is kept warm so graders do not hit a cold start. GitHub Actions is to be used sparingly because it is not free on a private repo (see section 8).

## 3. Dataset facts (measured 2026-12-18)

File: `brazilian-malware.csv` from `brazilian-malware.zip` in `github.com/fabriciojoc/brazilian-malware-dataset` (no licence stated; cite Ceschin et al., IEEE S&P 2018). The fetch script pins the repository commit and checks the archive's SHA-256. The full dataset is not committed.

- 50,181 rows, 27 inputs plus `Label` (0 goodware, 1 malware): 29,065 malware, 21,116 goodware.
- 43,411 distinct `SHA1` values; 6,770 rows repeat another row's hash; 18 hashes appear with both labels.
- `Magic`, `PE_TYPE` and `SizeOfOptionalHeader` are constant.
- `ImportedDlls`, `ImportedSymbols` (up to about 100 KB in one row) and `Identify` (28% empty) are text.
- `FirstSeenDate`: all malware is dated 2013–2019; goodware spans 1970–2100 with about 10,400 rows in 2013–2018; a date cut-off alone reaches 79% accuracy. It records collection, not a property of the file.

## 4. ML protocol

**Split.** A group-aware stratified 20% hold-out is taken first (groups = `SHA1`, seed 42) and written to `data/holdout.csv`; nothing else reads it until the final evaluation. The remaining 80% is the development set.

**Cross-validation.** `StratifiedGroupKFold(n_splits=10)` on the development set, same groups and seed. Every learned transformation sits inside the scikit-learn pipeline, so it is fitted on training folds only.

**Data analysis.** A script reports distributions, missing values, class balance, duplicates and leakage candidates on the development set only, and writes `reports/eda.json` plus figures. The 18 conflicting hashes are kept and documented as label noise.

**Features.**
- Numeric PE header fields, with constant columns removed by a variance filter in the pipeline.
- `ImportedDlls` and `ImportedSymbols` as TF-IDF token features with a capped vocabulary.
- `Identify` as a one-hot category with rare values pooled; empty is its own level.
- Excluded: `Label`, `SHA1`, `FirstSeenDate`.

**Feature-selection exploration.** Three feature sets are compared by CV on two fast models: numeric only; numeric plus text; numeric plus text reduced by truncated SVD. The choice and its justification go in the design document, along with the single `FirstSeenDate` comparison run.

**Models.** Logistic Regression, Decision Tree, Random Forest, PyTorch MLP (the four baselines); XGBoost, LightGBM, CatBoost (the three additional models).

**Tuning.** Randomised search per model with a fixed, documented budget (about 20 configurations for fast models, fewer for slow ones; a small fixed grid for the MLP with early stopping on an inner split). Primary metric AUC from malware-class probabilities; accuracy secondary. Each model's selected configuration is reported as mean ± SD over the 10 folds for both metrics.

**Selection.** Highest CV AUC wins; near-ties are resolved by accuracy, then by inference speed, memory and artifact size on a 512 MB host. Preprocessing, hyperparameters and the 0.5 threshold are frozen and committed before the hold-out is read. The winner is refitted on the full development set and scored once on the hold-out: AUC, accuracy, labeled confusion matrix.

**Reproducibility.** `scripts/fetch_data.py`, `scripts/split.py`, `scripts/eda.py`, `train.py`, `eval.py`; `make reproduce` runs them in order. Seeds are fixed and recorded. Results land in `reports/cv_results.json` and `reports/holdout.json`.

**Artifact.** `models/production.joblib` (full fitted pipeline) and `models/production.json` (model version, artifact SHA-256, feature schema, class mapping, threshold, library versions, dataset checksum, git commit of the training code). Both are committed.

## 5. Tools

All tools run code against the production pipeline. Results are stored server-side under the session and returned to the model as bounded summaries.

| Tool | Input | Returns |
|---|---|---|
| `predict_record` | `record` (inline object of the 27 features) or `record_ref` (a built-in example, or a row of an uploaded file) | predicted class, malware probability, threshold, model version, `result_id` |
| `predict_batch` | `file_id` | counts of malware, goodware and invalid rows; first rows of the per-row table; `result_id`; download link |
| `evaluate_labeled` | `file_id`, optional `min_accuracy` | sample counts, class mapping, confusion matrix, accuracy, AUC or the reason it is undefined, `meets_min_accuracy` when a minimum was given, `result_id` |
| `get_result` | `result_id`, filter (predicted class, error type, row ids), `limit` ≤ 50 | matching rows from a stored result |

Rules:
- Validation uses the saved schema: all 27 feature names, numeric types, `Label` never accepted as an input feature. Text fields may be empty; numeric fields may not.
- Batch rows are identified by 1-based row number and `SHA1`. An invalid row is kept in the output with status `invalid` and a reason, and is counted; nothing is dropped silently.
- `evaluate_labeled` returns a structured error asking for a labeled file when `Label` is absent, and reports accuracy and the confusion matrix with `auc: null` and an explanation when only one true class is present.
- Probabilities are described as model scores, not calibrated confidence.
- There is no explanation tool. The agent states that the output does not establish feature-level causes.

## 6. Agent

- A hand-written loop on the Anthropic Messages API with strict tool schemas, behind a small `ChatModel` interface so tests can script the model's replies.
- Limits per turn: 8 tool calls, a request timeout, and a daily call cap across the app. A tool failure is returned to the model as an error result; the loop then requires the reply to report the failure, and a test asserts that no success is claimed.
- Conditional task: the model calls `evaluate_labeled` with the user's minimum, reads the returned accuracy, and decides whether to call `predict_record`. If evaluation fails or accuracy is missing, it does not predict. The comparison flag is computed in code; the decision and the second call are the model's, and both show in the activity record.
- Ambiguous requests (no file, two files, no threshold for the conditional task) get a clarifying question.
- Uploaded content is never placed in the prompt. The model sees file ids, schema summaries and bounded result summaries only.
- Activity record: for each turn, the tools called, their arguments (long text truncated), status and key results. It is shown beside the chat and kept in the session.

## 7. Web application

- Flask app factory, server-rendered templates with a small amount of vanilla JavaScript; gunicorn with one worker and several threads.
- Chat page: message thread, CSV upload, buttons that load a pre-filled example record and the sample files, the activity panel, a per-row results table with CSV download, and the metrics and confusion matrix for evaluations.
- Routes: `/` chat, `/api/chat`, `/api/upload`, `/api/predict` (direct model route for integration tests), `/results/<id>` and its CSV, `/health` (status, model version, git commit), `/access`.
- Sessions: signed cookie holding a random session id; uploads and results live in a per-session directory with a time-to-live. Free-tier disks are ephemeral, so results are lost on restart; this is documented.
- Limits: upload type `.csv`, 20 MB, 10,000 rows; request size and rate limits; clear messages for model or tool timeouts.
- Logging: tool activity and errors as structured lines; no credentials or record contents.
- A token-guarded fault switch makes the next tool call in a session fail, for the required failure scenario.

## 8. Deployment and CI/CD

- Docker image on `python:3.12-slim` with the runtime requirements only (no PyTorch unless the MLP is selected).
- `render.yaml` with `autoDeploy: false`; the service is created through the Render API.
- One workflow, `ci.yml`: `lint` (ruff, gitleaks) → `test` (pytest with a coverage floor) → `docker` (build, start, `/health`) → `deploy` (pushes to `main` only, `needs` all three, triggers the deploy through the Render API and waits until `/health` reports the commit) → `smoke` (calls `/health` and one gated route, and reports the outcome in the run summary). Pull requests run the first three jobs when one is opened; none is planned.
- Gate evidence: one deliberately failing commit on `main`, showing `deploy` skipped, then its revert. The run link and a screenshot go in `docs/evidence/`.
- Keep-alive is an in-process self-ping of the public `/health` URL, switched by an environment variable. There is no scheduled workflow: a 10-minute cron would be about 4,300 billed runs a month.

**Keeping Actions usage low.** The repo is private, so Actions minutes are metered.
- `make ci` runs the same lint, tests and Docker check locally. A commit is pushed only after it passes there; CI is the gate, not the place to debug.
- Work is pushed once per phase, not per commit.
- The workflow triggers on pushes to `main` only, cancels superseded runs, caches dependencies, and ignores documentation-only changes.
- The `docker` and `deploy` jobs run only when application code, dependencies, the model artifact or deployment files changed.
- There is no browser-test job and no scheduled workflow.
- The gate evidence costs exactly two extra runs: the failing commit and its revert.

## 9. Tests

- **Unit:** schema validation, preprocessing, the model wrapper, class mapping, metric calculations against hand-computed expectations.
- **Integration:** `/api/predict`, batch prediction, labeled evaluation, and an agent request through `/api/chat`.
- **Agent (scripted model):** tool dispatch, argument validation, result handling, both branches of the conditional task, tool-call limit, and failure behaviour.
- **Required cases:** malformed and missing features, missing labels, a single-class file, a tool failure with the assertion that the agent does not report success.
- **Docs check:** every number in the deliverables matches `reports/*.json`.

## 10. Live agent evaluation

`scripts/agent_eval.py` drives the deployed app with the real model through nine scenarios: single prediction; batch prediction; conditional evaluation with prediction permitted; the same with prediction withheld; a false-negative follow-up; invalid input; missing labels; single-class evaluation; an injected tool failure. For each it records the request, expected behaviour, tools actually called, the observed reply, a check of every number against the tool output, and pass or fail. It runs once on the final build (a second run only if something is fixed) and writes `reports/agent_eval.json`, which stamps the build commit, model id and date.

## 11. Deliverables

`README.md` (with a "For graders" table), `deployed.md`, `evaluation-and-design.md`, `agent-evaluation.md`, `ai-tooling.md`, `.env.example`, `samples/` (a pre-filled record, a batch file, a labeled file, a single-class file, an unlabeled file, a file with invalid rows), `docs/demo-script.md` (timed for 8–10 minutes, covering every narration item in the brief), and `docs/evidence/`.

Tables of results in the markdown files are generated from `reports/*.json`. `ai-tooling.md` is updated at the end of every phase.

## 12. Phases

| Phase | Output | Done when |
|---|---|---|
| P0 | Project skeleton, pinned dependencies, Makefile, lint and an empty green CI | `make setup && make test` pass on a fresh clone |
| P1 | Data fetch, split, data analysis | checksums match; hold-out written; `reports/eda.json` exists |
| P2 | Training, CV table, selection, hold-out score, artifact | `make reproduce` regenerates the reports and an artifact with the same metrics |
| P3 | The four tools and their unit tests | required cases pass |
| P4 | Agent loop with scripted-model tests | both conditional branches and the failure case pass |
| P5 | Flask UI, access gate, sessions, integration tests | all three tasks work locally with the real model |
| P6 | Docker, Render service, gated CI, smoke test, gate evidence | a green commit is live and `/health` reports it; the red run shows deploy skipped |
| P7 | Live agent evaluation | nine scenarios recorded against the final build |
| P8 | Deliverables, demo script, one independent grading pass, one fix round | docs check passes; grading pass reports band 5 or lists what remains |

Each phase is implemented by an Opus subagent from a self-contained brief, its checks are run by a cheaper subagent, and I review the result before the next phase starts.

## 13. What Sean does

- Set a $50 limit on the key's workspace in the Anthropic Console.
- Record the 8–10 minute video from `docs/demo-script.md`, upload it to Google Drive, and give me the link for the README.
- Say when to make the repo public and invite `quantic-grader`, then submit on the Quantic dashboard.
- Rotate the Anthropic key and the access token after grading.

## 14. Out of scope

A model-explanation tool, a database, user accounts, an agent framework or MCP server, an LLM judge, an observability dashboard, calibration, threshold tuning, and any second evaluation arm.
