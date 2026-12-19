# Agent evaluation with the real AI model

This document reports the live evaluation of the deployed agent: ten scripted scenarios run against the public app with the configured AI model (Claude Sonnet 5.5), each judged by deterministic checks against the tool outputs. It is separate from the CI tests, which use a scripted stand-in for the model (see [evaluation-and-design.md, section 12](evaluation-and-design.md#12-testing-and-cicd)).

## 1. Method

**Driver.** `scripts/agent_eval.py` talks to the deployed service over its JSON API, as the browser does. Each scenario starts a fresh session (`POST /api/session/new`), loads the bundled sample files it needs into that session (`POST /api/samples/<name>`), sends one or two messages to `POST /api/chat`, and keeps the JSON each turn returns: the reply, the turn status, the activity record (tool names, arguments, status, key results, and the model step that requested each call), the full tool results and the app-written notices. For the failure scenario it first arms the fault switch for that session (`POST /api/admin/fault` with the admin token), so the next tool call fails on the server (once: a retry of the same call succeeds). Tokens come from the environment and are never written out. Everything is saved to `reports/agent_eval.json`, stamped with the deployed commit, the model id and the date.

**Model and settings.** The model and effort level are the deployed ones (`claude-sonnet-5-5`, effort `medium`; see `render.yaml`); the evaluation changes no setting. Each scenario runs once on the final build, without retries or choosing among runs.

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

The table below is generated from `reports/agent_eval.json`. For each scenario it gives the request, the expected behaviour, the tools actually called with their key arguments, the observed result, the numerical check and the pass or fail judgement, followed by the AI model, the evaluation date, the deployed commit and the pass rate.

<!-- PENDING:agent_eval -->

## 3. Reading the results

- The pass rate, failure patterns, AI model and evaluation date are part of the generated block above, so they always match `reports/agent_eval.json`.
- Each check records what it compared, so a failure can be traced to wrong tool use, a misreported number, a misleading statement, or a service error.
- The plan was one run on the final build, and a second run only if something had to be fixed; any such re-run is stated with the results.

**What this evaluation does not show.** One run per scenario with fixed wording shows that the agent can do each task with the real model; it does not measure how often it succeeds across varied phrasing. The model is not deterministic, so a repeat can differ in wording; the tool and number checks are written to be insensitive to wording.

## 4. How to re-run

```sh
# Needs the deployed URL, the access token and, for scenario 9 (fault), the admin token.
# Every run uses AI-model calls from the app's daily cap and API credit.
APP_ACCESS_TOKEN=... ADMIN_TOKEN=... \
  .venv/bin/python scripts/agent_eval.py --base-url https://<service>.onrender.com
# --only <id> runs one scenario; --out sets the report path (default reports/agent_eval.json)
```

See [deployed.md](deployed.md) for the service and [README.md](README.md#environment-variables) for the variables.
