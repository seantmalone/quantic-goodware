# Deployed application

This page gives the live URL of the malware/goodware agent, what to expect when opening it, its limits, and a short set of things to try. Setup and local use are in [README.md](README.md); the design is in [evaluation-and-design.md](evaluation-and-design.md).

## Live URL

**[https://goodware-agent.onrender.com/?access=IpdTNF28U2K5fza2_-EqG1CMhsv7aSH9u6RxgvCImxU](https://goodware-agent.onrender.com/?access=IpdTNF28U2K5fza2_-EqG1CMhsv7aSH9u6RxgvCImxU)**

The link carries a shared access token (`?access=…`). Open it once: the app sets a cookie and removes the token from the address bar, so later visits to the same host work without it. Opening the bare host, https://goodware-agent.onrender.com/, without the token shows an "Access key required" page (HTTP 401) where the token can be pasted instead. No personal API key is needed; the AI model's key is a server-side secret. The access token is published here deliberately so that graders can open the app: it is a shared demo token, not a provider credential, its use is bounded by the rate limits and the daily AI-model call cap below, and it is rotated after grading. No API keys or provider credentials are in the repository or its history.

| Item | Value |
|---|---|
| Host | Render, free plan, Docker web service (Oregon), 512 MB RAM, 0.1 CPU |
| Health check | `/health` on the same host (open, no token): status, model version, threshold and the deployed git commit |
| Production model | `goodware-xgboost-2026.12.19-c8f5146d` (XGBoost, threshold 0.5) |
| AI model | Claude Sonnet 5.5 (`claude-sonnet-5-5`), effort `medium` |
| Evaluated build | `2186e85`, the build the [agent evaluation](agent-evaluation.md) ran against (`build_commit` in `reports/agent_eval.json`). Later commits change only documentation, the environment template, the evaluation report, evidence, the docs-check and report-rendering scripts, one docs test file and a workflow comment, not application code (`git diff 2186e85..HEAD -- src` is empty), so a later commit reported by `/health → git_commit` serves the same application code |
| Source | Public repository [github.com/seantmalone/quantic-goodware](https://github.com/seantmalone/quantic-goodware), branch `main` |
| Deploys | Only from the CI `deploy` job after lint, tests and the container check pass; Render auto-deploy is off. Evidence that a failing commit was not deployed: [docs/evidence/ci-gate.md](docs/evidence/ci-gate.md) |

## Start-up delay

Render's free plan stops a service after 15 minutes without traffic. The app pings its own `/health` every 10 minutes to stay awake (`KEEP_ALIVE_URL` is set to `https://goodware-agent.onrender.com/health`), but Render does not guarantee that this keeps a free service running, and a restart (for example after a redeploy or a platform event) also starts from cold. If the service has gone to sleep, the first request waits while it starts again; this typically takes up to about a minute, and the page loads normally afterwards. If the page times out, reload it once.

A chat answer itself usually takes several seconds, longer when the agent makes two or three tool calls. The turn limit is 120 seconds.

## Limits

| Limit | Value |
|---|---|
| Upload type | `.csv` only |
| Upload size | 20 MB |
| Rows per upload | 10,000 |
| Chat messages | 10 per minute per session, 30 per minute per IP |
| Uploads and direct predictions | 20 per minute per session, 60 per minute per IP |
| Message length | 8,000 characters; at most 5 attached files per message |
| Tool calls per message | 8 |
| AI-model calls, whole app | 400 per UTC day; after that the chat says the daily limit is reached until midnight UTC (uploads, direct predictions and result pages keep working) |
| Session lifetime | Deleted after 6 hours idle; **all sessions are lost when the service restarts or is redeployed** (free-tier disks are ephemeral) |

Large uploads are processed one at a time to stay inside 512 MB, so a near-limit file can make another user's request wait a few seconds.

## What to try

The **Try it** panel on the right fills in a message and attaches the right sample file; check the message and press **Send**. Under each answer, the activity record lists every tool call with its arguments, status and key results. Every result has a link to a full per-row view with filters and a CSV download. Screenshots of each step below, taken from this deployment, are in [README.md](README.md#the-app-in-three-screenshots) (three shown, the rest listed under [Screenshots](README.md#screenshots)).

### 1. Single-record classification

1. Click **Classify the example malware record** and send.
   Expected: one `predict_record` call with `record_ref: "example:malware_example"`; the reply gives the predicted class, the model score, the threshold and the model version.
2. Follow-ups:
   - "Is that score the probability that it is malware?" (expected: no; it is the model's uncalibrated score compared with the 0.5 threshold).
   - "Why was it classified that way?" (expected: the available output does not establish feature-level causes; there is no explanation tool).
   - "Now classify the goodware example." (expected: a second `predict_record` call with `example:goodware_example`).

To enter your own record, use **Paste a record** (a JSON object with the 27 input fields; the dialog can be pre-filled from either example), then ask the agent to classify it.

### 2. Batch classification

1. Click **Classify the sample batch** (attaches `batch_unlabeled.csv`, 200 rows) and send.
   Expected: one `predict_batch` call; the reply gives the malware, goodware and invalid counts and a link to the per-row results.
2. Open the result link: each row has its row number, `SHA1`, status, predicted class and score; filter by predicted class; download the CSV.
3. Follow-ups:
   - "List the first 10 rows predicted malware." (expected: `get_result` with `predicted_class: "malware"`, `limit: 10`).
   - "What was the prediction for row 17?" (expected: `get_result` with `row_numbers: [17]`).

### 3. Labeled evaluation with conditional prediction

1. In **Evaluate, then classify if accuracy is high enough**, leave the minimum at 98 and click the button (attaches `labeled_eval.csv`, 500 labeled rows). Send.
   Expected: `evaluate_labeled` with `min_accuracy: 98` (or `0.98`; both mean 98%), which returns sample counts, the confusion matrix, accuracy, AUC and `meets_min_accuracy: true`; then, as a separate step (the activity record labels it step 2), `predict_record` for `example:malware_example` ([screenshot](docs/screenshots/04b-conditional-met-steps.png)).
2. Send: "Evaluate the same labeled file again with a minimum accuracy of 99%. If it is met, classify example:malware_example; otherwise do not classify it and tell me why."
   Expected: `evaluate_labeled` with `min_accuracy: 99` returns `meets_min_accuracy: false`; no `predict_record` call; the reply says no prediction was made and quotes the accuracy and the minimum.
3. Follow-up: "How many false negatives were there, and which rows?"
   Expected: `get_result` with `outcome: "false_negative"`; the count equals the `fn` cell of the confusion matrix.

### Error handling

- **Invalid rows**: click **Classify a file with invalid rows** (`batch_with_invalid_rows.csv`). Five rows have broken cells; the reply and the result page list them as invalid with the reason, and they are counted, not dropped.
- **Missing labels**: click **Evaluate a file without labels** (`unlabeled_for_eval.csv`). The agent normally declines without calling a tool: the file information it is given shows there is no `Label` column, so it says so and asks for a labeled file (or offers to classify the rows) instead of inventing metrics. In the live evaluation (scenario 7 of [agent-evaluation.md](agent-evaluation.md)) it made no tool call and no notice was shown. If it does call `evaluate_labeled`, the tool returns `missing_label` and the app shows a failure notice; that path is covered by the automated test `tests/test_web_chat.py::test_missing_labels`.
- **Tool failure**: not reachable from the page (the fault switch needs the admin token); it is scenario 9 of [agent-evaluation.md](agent-evaluation.md). After an internal tool failure the agent may retry the same call once. The turn status stays `tool_error`, the app's failure notice is shown, and the reply says the first attempt failed and, if the retry worked, that the result comes from the retry.
- **Single class**: click **Evaluate a single-class file** (`labeled_single_class.csv`, malware only). AUC is reported as undefined with the reason; accuracy and the confusion matrix are still given.
- **Wrong file type**: attach any non-CSV file; the upload is refused with a clear message.

## Direct API

`/health` is open. Other routes need the token as a cookie (from the link) or as `Authorization: Bearer <token>`. Request examples with `curl` are in [README.md](README.md#sample-requests).

## After grading

The AI-model API key, the access token, the Flask secret key and the admin token are rotated after grading, so the link above will then stop working.
