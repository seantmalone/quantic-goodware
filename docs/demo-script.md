# Demo video script (8–10 minutes)

This is the script for the narrated screen-share the brief requires: what to show, what to say, and the exact prompts and sample files to use, with a checklist mapping each required narration item to a timestamp. Numbers are taken from [evaluation-and-design.md](../evaluation-and-design.md) and the JSON reports; the expected tool outputs for the sample files were produced with the committed model.

## Before recording

- Open the live app with the token link from [deployed.md](../deployed.md) a few minutes early, so the service is awake. Click **New session** for a clean thread.
- Tabs ready: the app; `evaluation-and-design.md` on GitHub at section 5.1 (CV table) and section 7 (hold-out); the architecture diagram (section 9.1); `agent-evaluation.md` results; GitHub Actions with one green run (all five jobs) and the deliberately failing run with `deploy` skipped (`docs/evidence/`); Render service settings showing auto-deploy off.
- A terminal with the end of `make ci` output already run (lint, tests, coverage line), and `curl -s <base>/health` ready.
- Keep secrets off screen: do not show `.env`, the Render environment page, GitHub secrets, or the full token link (crop or blur the address bar if it still shows `?access=`).
- Zoom the browser so the activity record under each answer is readable.

## Script

### 0:00–0:30 Introduction

Show: the app's empty chat page.

Say: "This is Goodware, a malware-or-goodware classifier for Windows PE files, trained on the Brazilian malware dataset, with an AI agent that uses the trained model through tools. I'll cover how the model was trained and selected, its hold-out results, the system architecture, three live tasks with follow-ups, error handling, the agent evaluation, and the tests and CI/CD gate."

### 0:30–1:45 ML training approach

Show: `evaluation-and-design.md` sections 2 and 3.

Say:
- "The dataset has 50,181 rows and 27 input features. Many rows are copies of the same file: there are only 43,411 distinct SHA1 hashes. So before anything else I took a 20% hold-out grouped by SHA1 and stratified by label, so no file appears on both sides. That gives 40,144 development rows and 10,037 hold-out rows."
- "I excluded FirstSeenDate, because it records when a sample was collected, and the two classes were collected in different periods. Adding it raises CV AUC from 0.99724 to 0.99958 for LightGBM, which is leakage, not skill. SHA1 is used only as the group key and row identifier."
- "Features are the numeric header fields, a one-hot of the packer or compiler signature, and TF-IDF of the imported DLLs and functions. Everything learned sits inside one scikit-learn pipeline, so it's fitted on training folds only."
- "I trained seven models: the four baselines, Logistic Regression, Decision Tree, Random Forest and a PyTorch MLP, plus XGBoost, LightGBM and CatBoost. Each was tuned by randomised search, a full grid for the MLP, using 10-fold stratified group cross-validation on the development set. AUC from the malware-class probability is the primary metric, accuracy is secondary."

### 1:45–2:45 Cross-validation results and selection

Show: the CV table (section 5.1), then section 6.

Say:
- "Top three by mean CV AUC: LightGBM, AUC 0.99724 with accuracy 0.97541; XGBoost, AUC 0.99720 with accuracy 0.97564; Random Forest, AUC 0.99658 with accuracy 0.97038."
- "Bottom two: Logistic Regression, AUC 0.99180 with accuracy 0.96174; and Decision Tree, AUC 0.98795 with accuracy 0.94958. CatBoost and the MLP are in between."
- "The selection rule takes the best AUC, treats anything within 0.001 as tied, then uses accuracy, then production cost on a 512 MB host. LightGBM and XGBoost are statistically indistinguishable: they differ by far less than one fold's standard deviation. Memory was equal within 10 MB, and LightGBM was about 10% slower per prediction, just outside the 10% margin, so XGBoost was selected."
- "One honest note: I revised the tie-break rule once after seeing the CV results and before reading the hold-out, because the original version bucketed memory in a way that contradicted its own stated intent. Under the old rule LightGBM would have been chosen. That's documented, with the commit order showing the selection was frozen before the hold-out was scored."

### 2:45–3:15 Hold-out result

Show: section 7 of `evaluation-and-design.md`.

Say: "The selected production model is XGBoost, version goodware-xgboost-2026.12.19-c8f5146d, threshold 0.5. Refitted on the full development set and scored once on the 10,037-row hold-out, it reached AUC 0.99742 and accuracy 0.97669. The confusion matrix: 4177 true negatives, 47 false positives, 187 false negatives and 5626 true positives, with malware as the positive class. The same artifact gives identical metrics in the Linux production container."

### 3:15–4:15 Architecture

Show: the Mermaid diagram (section 9.1).

Say:
- "The browser talks to a Flask app on Render. Uploaded CSVs are validated and stored per session on the server; the AI model never sees file contents, only file ids and short summaries."
- "The agent is a hand-written loop around Claude Sonnet 5.5. It has four tools: predict_record, predict_batch, evaluate_labeled, and get_result for follow-up questions. The tools run the saved XGBoost pipeline in code, so every class, score, count and metric comes from the model, not from the language model."
- "For the conditional task, evaluate_labeled computes meets_min_accuracy in code; the agent reads it and decides whether to call predict_record. Every tool call appears in the activity record under the answer. Failures produce a notice written by the app, so they can't be hidden."
- "Limits: 8 tool calls per message, a 120-second turn limit, rate limits, 20 MB and 10,000-row uploads, and a daily cap on AI-model calls."

### 4:15–5:15 Demo 1: single record with follow-ups

Do:
1. Click **Try it → Classify the example malware record**. The message reads: `Classify the built-in example record example:malware_example.` Press **Send**.
2. Point at the activity record.

Say: "The agent called predict_record with the argument record_ref equal to example:malware_example. The tool returned predicted class malware, a model score, the 0.5 threshold, the model version and a result id, and the reply reports exactly those."

Follow-ups (type each, send, point at the activity record):
- `Is that score the probability that the file is malware?`
  Say: "No tool call needed; it correctly says the score is uncalibrated and not a confidence."
- `Why did the model classify it as malware?`
  Say: "There is no explanation tool, so it says the output doesn't establish feature-level causes, instead of inventing a reason."
- `Now classify the goodware example too.`
  Say: "A second predict_record call, with example:goodware_example; predicted goodware."

### 5:15–6:15 Demo 2: batch with per-record results and follow-ups

Do:
1. Click **Try it → Classify the sample batch** (attaches `batch_unlabeled.csv`, 200 rows). Message: `Classify every row of the attached file and summarise the counts.` Send.
2. Point at the activity record: `predict_batch` with the `file_id` of the attached file.
3. Click the result link. Show the per-row table (row number, SHA1, status, predicted class, score), filter **Predicted malware**, and click **Download CSV**.

Say: "predict_batch was called with the file id only; the CSV itself never goes to the AI model. Expected counts for this file: 111 malware, 89 goodware, 0 invalid. Each row is linked to its row number and SHA1, and the full table can be filtered and downloaded."

Follow-ups:
- `List the first 10 rows predicted malware.`
  Say: "get_result with result_id, predicted_class malware and limit 10."
- `What was the prediction for row 17?`
  Say: "get_result with row_numbers [17]."

### 6:15–7:45 Demo 3: labeled evaluation with conditional prediction, both outcomes

Do (permitted):
1. In **Try it → Evaluate, then classify if accuracy is high enough**, leave the minimum at **98** and click it (attaches `labeled_eval.csv`, 500 labeled rows). The message reads: `Evaluate the model on the attached labeled file. If the accuracy is at least 98%, classify the built-in example record example:malware_example; otherwise do not classify it and tell me why.` Send.
2. Point at the activity record: first `evaluate_labeled` with `file_id` and `min_accuracy` 98; then, in a separate step, `predict_record` with `example:malware_example`.

Say: "The evaluation returned 500 samples, accuracy 0.982, the AUC, and the confusion matrix: 209 true negatives, 1 false positive, 8 false negatives, 282 true positives. meets_min_accuracy is true because 0.982 is at least 0.98, so the agent went on to call predict_record."

Do (withheld): send
`Evaluate the same labeled file again with a minimum accuracy of 99%. If it is met, classify example:malware_example; otherwise do not classify it and tell me why.`

Say: "evaluate_labeled with min_accuracy 99. Accuracy 0.982 is below 0.99, meets_min_accuracy is false, and the activity record shows no predict_record call. The reply says no prediction was made and quotes both numbers."

Follow-up: `How many false negatives were there, and which rows?`

Say: "get_result with outcome false_negative on the stored evaluation. It reports 8, matching the confusion matrix, and lists their row numbers and SHA1s. A false negative here is a malware file the model called goodware."

### 7:45–8:20 Error handling

Do:
1. Click **Try it → Classify a file with invalid rows** (`batch_with_invalid_rows.csv`, 30 rows). Send.
   Say: "Five rows have broken cells, a blank number, text in a numeric column, a decimal in an integer column. They are kept, counted as invalid with the reason, and not dropped: expected 14 malware, 11 goodware, 5 invalid."
2. Click **Try it → Evaluate a file without labels** (`unlabeled_for_eval.csv`). Send.
   Say: "evaluate_labeled fails with missing_label. The app shows a failure notice, and the agent asks for a labeled file instead of reporting any metric."

Optional, if time allows: the injected tool failure from the agent evaluation (scenario 9), shown from its recorded result in `agent-evaluation.md`.

### 8:20–8:50 Agent evaluation results

Show: `agent-evaluation.md`, results table.

Say: "Separately from the mocked tests, I ran nine scenarios against the deployed app with the real model: single, batch, the conditional task in both outcomes, a false-negative follow-up, invalid input, missing labels, a single-class file, and an injected tool failure. Each is checked by code: which tools were called with which arguments, and whether every number in the reply equals the tool output." Then read the pass rate, model and date from the table, and name any failure pattern it lists.

### 8:50–9:40 Tests, CI gate and smoke test

Show, in order:
1. The terminal with the end of `make ci`: lint clean, tests passed, coverage above the 87% floor.
   Say: "Unit tests for schema, validation, metrics and class mapping; integration tests through the Flask app; agent tests with a scripted model covering both conditional branches and a tool failure, asserting that no success is reported after a failure."
2. GitHub Actions, the green run: lint → test → docker → deploy → smoke.
   Say: "Deploy needs lint, test and the container check to pass for the same commit, and only runs on main."
3. The deliberately failing run: a failed job and `deploy` and `smoke` skipped.
   Say: "When a test fails, deploy is skipped, and Render's auto-deploy is off, so there's no other path to production."
4. The smoke job's summary table, and `curl -s <base>/health` in the terminal showing the deployed commit and model version.
   Say: "After each deploy the smoke test checks /health reports the new commit, that the access gate is on, and that a real prediction works."

### 9:40–10:00 Close

Say: "To sum up: seven models compared with group-aware cross-validation, XGBoost selected and scored once on the hold-out at AUC 0.99742, and an agent that runs that model through four tools, with every number computed in code. The repository README has a table mapping each requirement to where it's met."

## Narration checklist

| Brief requirement | Time |
|---|---|
| Concise description of the training approach, mentioning all models trained | 0:30–1:45 |
| AUC and accuracy of the top three models by 10-fold CV (LightGBM, XGBoost, Random Forest) | 1:45–2:45 |
| AUC and accuracy of the bottom two models by 10-fold CV (Logistic Regression, Decision Tree) | 1:45–2:45 |
| Selected production model and its hold-out AUC and accuracy | 2:45–3:15 |
| Overall agent and ML system architecture | 3:15–4:15 |
| Demo: single-record classification, the model-tool call (name, arguments, response), follow-ups | 4:15–5:15 |
| Demo: batch CSV classification, per-record results, follow-ups | 5:15–6:15 |
| Demo: labeled evaluation with AUC, accuracy and confusion matrix, then prediction or withheld prediction by the accuracy threshold, then a false-negative question | 6:15–7:45 |
| At least one invalid-input or error-handling case | 7:45–8:20 |
| Concise explanation of agent evaluation results | 8:20–8:50 |
| Automated tests, evidence that CI/CD gates deployment on tests, post-deployment smoke-test result | 8:50–9:40 |
| Explain tool names, tool-call arguments and final response for each task | 4:15–7:45 (activity record) |
| Length 8–10 minutes | about 10:00 in total; trim the optional parts if over |
