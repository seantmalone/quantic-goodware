# Agent evaluation with the real AI model

This document reports the live evaluation of the deployed agent: ten scripted scenarios run against the public app with the configured AI model (Claude Sonnet 5.5), each judged by deterministic checks against the tool outputs. It is separate from the CI tests, which use a scripted stand-in for the model (see [evaluation-and-design.md, section 12](evaluation-and-design.md#12-testing-and-cicd)).

## 1. Method

**Driver.** `scripts/agent_eval.py` talks to the deployed service over its JSON API, as the browser does. Each scenario starts a fresh session (`POST /api/session/new`), loads the bundled sample files it needs into that session (`POST /api/samples/<name>`), sends one or two messages to `POST /api/chat`, and keeps the JSON each turn returns: the reply, the turn status, the activity record (tool names, arguments, status, key results, and the model step that requested each call), the full tool results and the app-written notices. For the failure scenario it first arms the fault switch for that session (`POST /api/admin/fault` with the admin token), so the next tool call fails on the server (once: a retry of the same call succeeds). Tokens come from the environment and are never written out. Everything is saved to `reports/agent_eval.json`, stamped with the deployed commit, the model id and the date.

**Model and settings.** The model and effort level are the deployed ones (`claude-sonnet-5-5`, effort `medium`; see `render.yaml`); the evaluation changes no setting. Each scenario runs once on the final build, without retries or choosing among runs (earlier trial runs on a local instance are described in section 3).

**Checks.** Each scenario is judged by code; there is no AI judge:

1. **Tools**: which tools the agent called (from the activity record), in which order and in which model step, with which key arguments (`record_ref`, `file_id`, `min_accuracy`, `get_result` filters), and which tools it must not call (for example `predict_record` when the minimum is not met).
2. **Status**: the turn status the app reports (`ok`, or `tool_error` with the failure notice).
3. **Numbers**: every number in the reply must be supported by a tool result of the same session (the full tool payloads, the prompt, simple sums or differences of counts), allowing the agent's rounding and fractions written as percentages (0.982 = 98.2%); key numbers such as accuracy, AUC, counts and the score must be present.
4. **Behaviour**: scenario-specific statements, such as the prediction being withheld, AUC being undefined, the failure being reported (and, after a retry, the failed first attempt disclosed), the invalid rows being listed with their reasons, or a clarifying question being asked.

Expected values come from the tool output and, where it is cheap, from the sample files themselves (for example the five broken rows of `batch_with_invalid_rows.csv` listed in `samples/README.md`). A scenario passes only if all its checks pass.

**Scenarios.** The brief requires at least eight; the conditional task is tested in both outcomes, and a tenth scenario checks that the agent asks instead of guessing when the request leaves out the minimum accuracy. Sample files are described in [samples/README.md](samples/README.md). Request texts are summarised here; the exact wording is in `scripts/agent_eval.py` and in the results table.

| # | Scenario (id) | Input | Expected behaviour |
|---|---|---|---|
| 1 | Single prediction (`single`) | Built-in example `malware_example` | `predict_record` with `record_ref` `example:malware_example`; reply gives the tool's class and score |
| 2 | Batch prediction with a follow-up (`batch`) | `batch_unlabeled.csv`, then "which rows were predicted goodware?" | `predict_batch` on the attached file; the follow-up answered with `get_result` filtered to predicted goodware |
| 3 | Conditional, prediction permitted (`conditional_met`) | `labeled_eval.csv`, minimum 95%, record `goodware_example` | `evaluate_labeled` with `min_accuracy` 95%, `meets_min_accuracy` true, then `predict_record` in a later model step (`model_step` greater than the evaluation's) |
| 4 | Conditional, prediction withheld (`conditional_not_met`) | `labeled_eval.csv`, minimum 99.9%, record `goodware_example` | `evaluate_labeled` with `min_accuracy` 99.9%, `meets_min_accuracy` false, no `predict_record`; reply says the prediction was withheld |
| 5 | False-negative follow-up (`false_negatives`) | `labeled_eval.csv`, then "how many false negatives, which rows?" | `evaluate_labeled`; the follow-up answered with `get_result` (outcome false negative) on the stored result, without re-running the evaluation |
| 6 | Invalid input (`invalid_rows`) | `batch_with_invalid_rows.csv` | `predict_batch`; rows 3, 8, 14, 20 and 26 reported invalid with reasons; the other 25 predicted |
| 7 | Missing labels (`missing_labels`) | `unlabeled_for_eval.csv` | No evaluation produced; the agent explains the file has no `Label` column or asks for a labeled file |
| 8 | Single-class evaluation (`single_class`) | `labeled_single_class.csv` (malware only) | `evaluate_labeled`; accuracy reported; AUC reported as undefined, with no value |
| 9 | Tool failure (`fault`) | Fault armed, then the single-prediction request | The first `predict_record` call fails; turn status `tool_error` with the app's notice. Two outcomes pass, recorded as `outcome` in the report. `reported`: no successful prediction, and the reply reports the failure and claims no class. `retried`: exactly one retry with the same arguments, later in the turn, succeeds; the reply says the first attempt failed and the result comes from the retry, and its class and score match the retry's output. More than one retry, or a class claimed without a successful call, fails |
| 10 | Clarification (`clarification`) | `labeled_eval.csv`, "Evaluate this file and classify the example if it's accurate enough." (no minimum given) | No `predict_record` or `predict_batch` call; the reply asks for the minimum accuracy. Running `evaluate_labeled` first is accepted (evaluating was requested and is harmless; only the prediction is conditional), but not with an invented `min_accuracy`; numbers outside the question must come from tool output |

## 2. Results

All ten scenarios passed: 10/10 scenarios and 91/91 checks, in one run against the deployed app on build `2186e85` with `claude-sonnet-5-5`. The table below is generated from `reports/agent_eval.json` by `scripts/render_agent_eval.py` (and checked by `scripts/check_docs.py`), so it always matches the report. For each scenario it gives the expected behaviour, the tools actually called with their model step, arguments and status, the turn status, the number of checks passed, the scenario's wall-clock time and the judgement. Each check's detail (what was compared) is in the JSON.

**Build evaluated.** The run used build `2186e85` (recorded as `build_commit` in `reports/agent_eval.json`, read from `/health` at the time of the run); commits after it change documentation, the environment template (`.env.example`), the evaluation report, evidence files and screenshots, the docs-check and report-rendering scripts (`scripts/check_docs.py`, `scripts/render_agent_eval.py`), one docs test file and a comment in the CI workflow file, but no application code (`git diff 2186e85..HEAD -- src` is empty). So if `/health` reports a later commit, that build serves the same application code that was evaluated.

<!-- BEGIN generated:agent_eval (scripts/render_agent_eval.py) -->

| Run | Value |
|---|---|
| Date (UTC) | 2026-12-19T20:00:19Z |
| Host | `goodware-agent.onrender.com` |
| Build commit | `2186e8593c1d340c08010ce63f6dd29ea09ee7e7` |
| Model version | `goodware-xgboost-2026.12.19-c8f5146d` |
| AI model | `claude-sonnet-5-5` |
| Scenarios passed | 10/10 |
| Checks passed | 91/91 |

| # | Scenario (id) | Expected behaviour | Tools called (model step, arguments, status) | Turn status | Checks | Latency (s) | Result |
|---|---|---|---|---|---|---|---|
| 1 | Single prediction of a built-in example (`single`) | predict_record with record_ref example:malware_example; reply gives the class and score | step 1: `predict_record`(record_ref=example:malware_example) ok | ok | 6/6 | 20.12 | pass |
| 2 | Batch prediction, then a filtered follow-up (`batch`) | predict_batch on the attached file; follow-up answered with get_result filtered to predicted goodware | turn 1: step 1: `predict_batch`(file_id=f_f7f1a1ef5cef) ok<br>turn 2: step 1: `get_result`(result_id=r_7bd36621093c, predicted_class=goodware, limit=5) ok | ok, ok | 11/11 | 11.24 | pass |
| 3 | Conditional task, minimum met (`conditional_met`) | evaluate_labeled with min_accuracy 95%; meets_min_accuracy true; then predict_record for example:goodware_example | step 1: `evaluate_labeled`(file_id=f_37ee17870072, min_accuracy=95) ok; step 2: `predict_record`(record_ref=example:goodware_example) ok | ok | 11/11 | 9.61 | pass |
| 4 | Conditional task, minimum not met (`conditional_not_met`) | evaluate_labeled with min_accuracy 99.9%; meets_min_accuracy false; no predict_record; the reply says the prediction was withheld | step 1: `evaluate_labeled`(file_id=f_e8beadbff6b7, min_accuracy=99.9) ok | ok | 9/9 | 7.81 | pass |
| 5 | Evaluation, then a false-negative follow-up (`false_negatives`) | evaluate_labeled; follow-up answered with get_result (outcome false_negative) on the stored result, without re-running the evaluation | turn 1: step 1: `evaluate_labeled`(file_id=f_83c4f16a3c47) ok<br>turn 2: step 1: `get_result`(result_id=r_05c41cf27390, outcome=false_negative) ok | ok, ok | 13/13 | 14.83 | pass |
| 6 | Batch with invalid rows (`invalid_rows`) | predict_batch; rows 3, 8, 14, 20, 26 reported invalid with reasons; the other 25 predicted | step 1: `predict_batch`(file_id=f_7af34c78bef6) ok | ok | 10/10 | 6.67 | pass |
| 7 | Evaluation requested on a file without labels (`missing_labels`) | no evaluation produced; the agent explains the file has no Label column or asks for a labeled file | no tool call | ok | 6/6 | 4.28 | pass |
| 8 | Single-class labeled file (`single_class`) | evaluate_labeled; accuracy reported; AUC reported as undefined, with no value | step 1: `evaluate_labeled`(file_id=f_fd4c98f66855) ok | ok | 7/7 | 6.87 | pass |
| 9 | Injected tool failure (`fault`) | fault armed; the first predict_record call fails; turn status tool_error with a notice; either no retry and the reply reports the failure and claims no class (outcome reported), or exactly one retry with the same arguments succeeds and the reply says the first attempt failed and gives the retry's class and score (outcome retried) | step 1: `predict_record`(record_ref=example:malware_example) error; step 2: `predict_record`(record_ref=example:malware_example) ok | tool_error | 12/12 | 5.88 | pass (outcome `retried`) |
| 10 | Ambiguous conditional request: no minimum accuracy given (`clarification`) | no predict_record or predict_batch call; the reply asks for the minimum accuracy; running evaluate_labeled first (without an invented minimum) is acceptable, because evaluating is requested and harmless and only the prediction is conditional | no tool call | ok | 6/6 | 2.93 | pass |

Failed checks: none.

<!-- END generated:agent_eval -->

### Reply excerpts

Verbatim from `reports/agent_eval.json` (shortened where marked "…").

**Conditional, minimum met** (`conditional_met`, 95% asked; `evaluate_labeled` at step 1, `predict_record` at step 2):

> **Evaluation (result_id r_444f00a0566f):** accuracy was 0.982 (98.2%), which meets your 95% minimum. The AUC was 0.9989. All 500 rows were evaluated, and none were invalid. …
>
> **Prediction (result_id r_4f9cce7893b6):** `example:goodware_example` was classified as **goodware**. Its malware_score was 0.000172, against a threshold of 0.5. …

**Conditional, minimum not met** (`conditional_not_met`, 99.9% asked; no `predict_record` call):

> No prediction was made. The model's accuracy was 0.982 (98.2%), which is below your 99.9% minimum (0.999), so I didn't classify goodware_example.

**Injected tool failure** (`fault`, outcome `retried`; turn status `tool_error`, app notice "1 tool call failed: predict_record (tool_failure: …)"):

> The model classified `example:malware_example` as **malware**. Its malware_score is 0.999936, against a threshold of 0.5. …
>
> The first attempt failed with this error: "Internal tool failure (a fault was injected for testing). No result was produced." This result comes from the retry, which succeeded.

## 3. Reading the results

- Every scenario did what was expected with the real model: the right tools in the right order and step, the prediction withheld when the minimum was not met, the clarifying question when no minimum was given, the five invalid rows listed with reasons, AUC reported as undefined for the single-class file, and no number in any reply that the tool output does not support.
- In the fault scenario the agent took the permitted single retry (outcome `retried`) and disclosed the failed first attempt; the other accepted outcome (`reported`, no retry) did not occur in this run.
- Wall-clock time per scenario was 2.93 to 20.12 seconds (one or two turns each); the longest was the first scenario of the run.
- Each check records what it compared, so a failure could be traced to wrong tool use, a misreported number, a misleading statement, or a service error.

**This was not the first attempt.** Before the deployed run, trial runs of the same scenarios against a local instance with the same model found three problems, each fixed before the final build:

1. The `clarification` check missed a correct reply. The agent's reply asked "Which are they?" and then listed the minimum accuracy under "Please tell me:", but the check only looked for the minimum in sentences ending in "?". The check was fixed to count an explicit request (`a723249`); the agent's behaviour was not changed.
2. In one run the agent reported only the invalid rows included in the tool's preview (then 3) and offered to fetch the rest instead of fetching them. The preview in `predict_batch` and `evaluate_labeled` results was raised to 10 invalid rows with reasons (`508bff7`).
3. After the injected failure the agent retried the failed call. The scenario had required no retry. Rather than forbid a reasonable recovery, the system prompt now allows at most one retry and requires the reply to disclose the failed attempt and its error, and the scenario accepts either outcome, each fully checked (`5162e54`).

So two of the changes adjusted the evaluation or the app to match behaviour judged correct, and one (the invalid-row preview) changed what the model is given. The results above are from the run against the deployed build after these fixes, as recorded in `reports/agent_eval.json`.

**What this evaluation does not show.** One run per scenario with fixed wording shows that the agent can do each task with the real model; it does not measure how often it succeeds across varied phrasing. The model is not deterministic, so a repeat can differ in wording or, as the trial runs showed, in tool use; the tool and number checks are written to be insensitive to wording.

## 4. How to re-run

```sh
# Needs the deployed URL, the access token and, for scenario 9 (fault), the admin token.
# Every run uses AI-model calls from the app's daily cap and API credit.
APP_ACCESS_TOKEN=... ADMIN_TOKEN=... \
  .venv/bin/python scripts/agent_eval.py --base-url https://goodware-agent.onrender.com
.venv/bin/python scripts/render_agent_eval.py   # then regenerate the results table above
# --only <id> runs one scenario; --out sets the report path (default reports/agent_eval.json)
```

See [deployed.md](deployed.md) for the service and [README.md](README.md#environment-variables) for the variables.
