# Demo video script (8–10 minutes)

This is the script for the narrated screen-share the brief requires: what to show, what to say, and the exact prompts and sample files to use, with a checklist mapping each required narration item to a timestamp. Numbers are taken from [evaluation-and-design.md](../evaluation-and-design.md) and the JSON reports; the expected tool outputs for the sample files were produced with the committed model.

## Before recording

- Open the live app with the token link from [deployed.md](../deployed.md) a few minutes early, so the service is awake. Click **New session** for a clean thread.
- Tabs ready: the app; `evaluation-and-design.md` on GitHub at section 5.1 (CV table) and section 7 (hold-out); the architecture diagram (section 9.1); `agent-evaluation.md` results; GitHub Actions with the green run 50532394352 (all five jobs) and the deliberately failing run 50532092660 with `docker`, `deploy` and `smoke` skipped (links in [docs/evidence/ci-gate.md](evidence/ci-gate.md)); Render service settings showing auto-deploy off.
- A terminal in the repository with the virtual environment installed, ready to run `make test` live (about 30 seconds), and `curl -s <base>/health` ready.
- Keep secrets off screen: do not show `.env`, the Render environment page, GitHub secrets, or the full token link (crop or blur the address bar if it still shows `?access=`).
- Zoom the browser so the activity record under each answer is readable.
- Timing: the free host answers a chat turn in roughly 5–20 seconds, so the script uses nine live agent turns. Speak over the wait; skip the "if time allows" lines when behind.

## Script

### 0:00–0:30 Introduction

Show: the app's empty chat page.

Say: "This is Goodware, a malware-or-goodware classifier for Windows PE files, trained on the Brazilian malware dataset, with an AI agent that uses the trained model through tools. I'll cover how the model was trained and selected, its hold-out results, the system architecture, three live tasks with follow-ups, an error case, the agent evaluation, and the tests and CI/CD gate."

### 0:30–1:45 ML training approach

Show: `evaluation-and-design.md` sections 2 and 3.

Say:
- "The dataset has 50,181 rows and 27 input features. Many rows are copies of the same file: there are only 43,411 distinct SHA1 hashes. So before anything else I took a 20% hold-out grouped by SHA1 and stratified by label, so no file appears on both sides. That gives 40,144 development rows and 10,037 hold-out rows."
- "I excluded FirstSeenDate, because it records when a sample was collected, and the two classes were collected in different periods. Adding it raises CV AUC from 0.99724 to 0.99958 for LightGBM, which is leakage, not skill. SHA1 is used only as the group key and row identifier."
- "Features are the numeric header fields, a one-hot of the packer or compiler signature, and TF-IDF of the imported DLLs and functions. Everything learned sits inside one scikit-learn pipeline, so it's fitted on training folds only."
- "I trained seven models: the four baselines, Logistic Regression, Decision Tree, Random Forest and a PyTorch MLP, plus XGBoost, LightGBM and CatBoost. Each was tuned by randomised search, a full grid for the MLP, using 10-fold stratified group cross-validation on the development set. AUC from the malware-class probability is the primary metric, accuracy is secondary."

### 1:45–2:55 Cross-validation results and selection

Show: the CV table (section 5.1), then section 6.

Say:
- "Top three by mean CV AUC: LightGBM, AUC 0.99724 with accuracy 0.97541; XGBoost, AUC 0.99720 with accuracy 0.97564; Random Forest, AUC 0.99658 with accuracy 0.97038."
- "Bottom two: Logistic Regression, AUC 0.99180 with accuracy 0.96174; and Decision Tree, AUC 0.98795 with accuracy 0.94958. CatBoost and the MLP are in between."
- "The selection rule takes the best AUC, treats anything within 0.001 as tied, then uses accuracy, then production cost on a 512 MB host. LightGBM and XGBoost are statistically tied, so either is defensible. Memory was equal within 10 MB, and XGBoost is both faster and the smaller artifact, so it was selected."
- "One honest note: the tie-break was revised once, after the CV results and the cost measurements were known and before the hold-out was read. The code's first version compared memory in 10 MB buckets and would have picked LightGBM on a bucket edge. My design spec, written before training, put speed first, and both its order and the revised rule pick XGBoost. Section 6.4 has the details and the commit order."

### 2:55–3:25 Hold-out result

Show: section 7 of `evaluation-and-design.md`.

Say: "The selected production model is XGBoost, version goodware-xgboost-2026.12.19-c8f5146d, threshold 0.5. Refitted on the full development set and scored once on the 10,037-row hold-out, it reached AUC 0.99742 and accuracy 0.97669. The confusion matrix: 4177 true negatives, 47 false positives, 187 false negatives and 5626 true positives, with malware as the positive class. The same artifact gives identical metrics in the Linux production container."

### 3:25–4:25 Architecture

Show: the Mermaid diagram (section 9.1).

Say:
- "The browser talks to a Flask app on Render. Uploaded CSVs are validated and stored per session on the server; the AI model never sees file contents, only file ids and short summaries."
- "The agent is a hand-written loop around Claude Sonnet 5.5. It has four tools: predict_record, predict_batch, evaluate_labeled, and get_result for follow-up questions. The tools run the saved XGBoost pipeline in code, so every class, score, count and metric comes from the model, not from the language model."
- "For the conditional task, evaluate_labeled computes meets_min_accuracy in code; the agent reads it and decides whether to call predict_record. Every tool call appears in the activity record under the answer. Failures produce a notice written by the app, so they can't be hidden."
- "Limits: 8 tool calls per message, a 120-second turn limit, rate limits, 20 MB and 10,000-row uploads, and a daily cap on AI-model calls."

### 4:25–5:25 Demo 1: single record with follow-ups

Do:
1. Click **Try it → Classify the example malware record**. The message reads: `Classify the built-in example record example:malware_example.` Press **Send**.
2. Point at the activity record.

Say: "The agent called predict_record with the argument record_ref equal to example:malware_example. The tool returned predicted class malware, a model score, the 0.5 threshold, the model version and a result id, and the reply reports exactly those."

Follow-up (type, send, point at the activity record): `Why did the model classify it as malware?`

Say: "No tool call this time. There is no explanation tool, so it says the output doesn't establish feature-level causes, instead of inventing a reason."

Second follow-up: `Is that score a probability?`

Say: "Again no tool call. The score is the model's output for the malware class, compared with the 0.5 threshold; it isn't a calibrated probability, and the agent is instructed not to present it as a percentage confidence."

### 5:25–6:30 Demo 2: batch with per-record results and follow-ups

Do:
1. Click **Try it → Classify the sample batch** (attaches `batch_unlabeled.csv`, 200 rows). Message: `Classify every row of the attached file and summarise the counts.` Send.
2. Point at the activity record: `predict_batch` with the `file_id` of the attached file.
3. While the follow-up runs (next step), click the result link: the per-row table (row number, SHA1, status, predicted class, score), the **Predicted malware** filter and **Download CSV**.

Say: "predict_batch was called with the file id only; the CSV itself never goes to the AI model. Expected counts for this file: 111 malware, 89 goodware, 0 invalid. Each row keeps its row number and SHA1, and the full table can be filtered and downloaded."

Follow-up: `List the first 10 rows predicted malware.`

Say: "get_result with the result_id, predicted_class malware and limit 10: the answer comes from the stored per-row results, not from memory."

Second follow-up: `What was predicted for row 17?`

Say: "get_result again, this time with row_numbers 17: the row's SHA1, predicted class and score come from the same stored result."

### 6:30–7:40 Demo 3: labeled evaluation with conditional prediction, then false negatives

Do:
1. In **Try it → Evaluate, then classify if accuracy is high enough**, leave the minimum at **98** and click it (attaches `labeled_eval.csv`, 500 labeled rows). The message reads: `Evaluate the model on the attached labeled file. If the accuracy is at least 98%, classify the built-in example record example:malware_example; otherwise do not classify it and tell me why.` Send.
2. Point at the activity record and its **step** labels: `evaluate_labeled` with `file_id` and `min_accuracy` 98 at step 1; `predict_record` with `example:malware_example` at step 2.

Say: "The evaluation returned 500 samples, accuracy 0.982, the AUC, and the confusion matrix: 209 true negatives, 1 false positive, 8 false negatives, 282 true positives. meets_min_accuracy is true because 0.982 is at least 0.98. The step labels show the prediction was requested in a second model step, after the agent had read the evaluation. The app enforces that: a prediction asked for in the same step as an evaluation is not run."

Follow-up: `How many false negatives were there, and which rows?`

Say: "get_result with outcome false_negative on the stored evaluation, without re-running it. It reports 8, matching the confusion matrix, and lists their row numbers and SHA1s. A false negative here is a malware file the model called goodware."

If time allows, the withheld branch live: `Evaluate the same labeled file again with a minimum accuracy of 99%. If it is met, classify example:malware_example; otherwise do not classify it and tell me why.` Say: "Accuracy 0.982 is below 0.99, so there is no predict_record call, and the reply quotes both numbers." Otherwise say: "The withheld branch, where the minimum isn't met and no prediction is made, is scenario 4 of the recorded agent evaluation," and show its row in `agent-evaluation.md`.

### 7:40–8:05 Error handling

Do: click **Try it → Classify a file with invalid rows** (`batch_with_invalid_rows.csv`, 30 rows). Send.

Say: "Five rows have broken cells: a blank number, text in a numeric column, a decimal in an integer column. They are kept, counted as invalid with the reason, and not dropped: expected 14 malware, 11 goodware, 5 invalid. The rows' reasons are in the result table."

If time allows: point to the injected tool failure (scenario 9) and the missing-labels case (scenario 7) in `agent-evaluation.md`. Say: "After an internal tool failure the agent may retry the same call once. Either way the status stays tool_error, the app's notice is shown, and the reply has to say that the first attempt failed; scenario 9 records which of the two happened. For a file without labels the agent normally declines without calling a tool, because the file information shows there is no Label column; that is what happened in scenario 7, so no notice was shown. If it does call evaluate_labeled, the tool returns missing_label and the app shows a failure notice; that path is covered by the automated test test_missing_labels in tests/test_web_chat.py."

### 8:05–8:30 Agent evaluation results

Show: `agent-evaluation.md`, results table.

Say: "Separately from the mocked tests, I ran ten scenarios against the deployed app with the real model: the three tasks, both conditional outcomes, follow-ups, invalid input, missing labels, a single-class file, an injected tool failure, and an ambiguous request where the agent has to ask for the minimum accuracy. Code checks each one: which tools were called, with which arguments and in which step, and whether every number in the reply matches the tool output. On the deployed build all passed: 10/10 scenarios and 91/91 checks, with Claude Sonnet 5.5 on 19 December. In the failure scenario the agent retried once and said that the first attempt had failed. This wasn't the first attempt: trial runs on a local instance found three problems, a check that was too strict, an invalid-row preview that was too short, and an unplanned retry, and those were fixed before this run."

### 8:30–9:20 Tests, CI gate and smoke test

Show, in order:
1. In the terminal, run `make test` live (about 30 seconds; all tests pass).
   Say while it runs: "Unit tests for schema, validation, metrics and class mapping; integration tests through the Flask app; agent tests with a scripted model covering both conditional branches, the same-step refusal and a tool failure, asserting that no success is reported for a failed call. CI also runs lint and a coverage floor of 87%."
2. GitHub Actions, the green run: lint → test → docker → deploy → smoke.
   Say: "Deploy needs lint, test and the container check to pass for the same commit, and only runs on main."
3. The deliberately failing run (50532092660): `test` failed; `docker`, `deploy` and `smoke` skipped.
   Say: "When a test fails, deploy is skipped, and Render's auto-deploy is off, so there's no other path to production. After this run the live /health still reported the previous commit."
4. The smoke job's summary table, and `curl -s <base>/health` in the terminal showing the deployed commit and model version.
   Say: "After each deploy the smoke test checks /health reports the new commit, that the access gate is on, and that a real prediction works."

### 9:20–9:35 Close

Say: "To sum up: seven models compared with group-aware cross-validation, XGBoost selected and scored once on the hold-out at AUC 0.99742, and an agent that runs that model through four tools, with every number computed in code. The repository README has a table mapping each requirement to where it's met."

## Narration checklist

| Brief requirement | Time |
|---|---|
| Concise description of the training approach, mentioning all models trained | 0:30–1:45 |
| AUC and accuracy of the top three models by 10-fold CV (LightGBM, XGBoost, Random Forest) | 1:45–2:55 |
| AUC and accuracy of the bottom two models by 10-fold CV (Logistic Regression, Decision Tree) | 1:45–2:55 |
| Selected production model and its hold-out AUC and accuracy | 2:55–3:25 |
| Overall agent and ML system architecture | 3:25–4:25 |
| Demo: single-record classification, the model-tool call (name, arguments, response), follow-up questions | 4:25–5:25 |
| Demo: batch CSV classification, per-record results, follow-up questions | 5:25–6:30 |
| Demo: labeled evaluation with AUC, accuracy and confusion matrix, then prediction or withheld prediction by the accuracy threshold, then a false-negative question | 6:30–7:40 |
| At least one invalid-input or error-handling case | 7:40–8:05 |
| Concise explanation of agent evaluation results | 8:05–8:30 |
| Automated tests (run live), evidence that CI/CD gates deployment on tests, post-deployment smoke-test result | 8:30–9:20 |
| Explain tool names, tool-call arguments and final response for each task | 4:25–8:05 (activity record) |
| Length 8–10 minutes | 9:35 planned, with the "if time allows" lines as optional extras; nine live agent turns |
