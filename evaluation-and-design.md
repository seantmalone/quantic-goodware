# Evaluation and design

This document records how the malware/goodware model was built, compared, selected and tested, and how the agent and web application around it are designed. Every number below is copied from `reports/*.json` or `models/production.json` (rounded to five decimals unless stated) and checked by `scripts/check_docs.py`.

Related documents: [README.md](README.md) (setup and commands), [agent-evaluation.md](agent-evaluation.md) (live agent scenarios), [deployed.md](deployed.md) (live URL and limits), [ai-tooling.md](ai-tooling.md).

## Contents

1. [Problem and data](#1-problem-and-data)
2. [Data preparation](#2-data-preparation)
3. [Cross-validation protocol](#3-cross-validation-protocol)
4. [Feature-set choice](#4-feature-set-choice)
5. [Models, search spaces and results](#5-models-search-spaces-and-results)
6. [Model selection](#6-model-selection)
7. [Hold-out evaluation](#7-hold-out-evaluation)
8. [Production artifact and Docker parity](#8-production-artifact-and-docker-parity)
9. [Agent design](#9-agent-design)
10. [Web application, security and limits](#10-web-application-security-and-limits)
11. [Memory on a 512 MB host](#11-memory-on-a-512-mb-host)
12. [Testing and CI/CD](#12-testing-and-cicd)
13. [Limitations and next steps](#13-limitations-and-next-steps)

## 1. Problem and data

Static malware detection: predict from Portable Executable (PE) header features whether a Windows executable is malware (`Label` 1) or goodware (`Label` 0). No executables are handled; inputs are feature records.

| Item | Value | Source |
|---|---|---|
| Dataset | `brazilian-malware.csv` from `github.com/fabriciojoc/brazilian-malware-dataset`, commit `9f0d8a65a42a87eb0944a67fecc03934bace2d20` | `reports/split.json` |
| Archive SHA-256 | `657136309532868b78b646b14716013d5c36681f5d4bd008536523c1912ea7b7` | `reports/split.json` |
| CSV SHA-256 | `d13e54cf1970ffedbf1043196c135da3187c90a82e397f681d843ed320249242` | `reports/split.json` |
| Rows | 50,181 (29,065 malware, 21,116 goodware; malware fraction 0.5792) | `reports/split.json` |
| Distinct `SHA1` values | 43,411 | `reports/split.json` |
| Columns | 27 inputs plus `Label` | `models/production.json` |
| Citation | Ceschin et al., "The Need for Speed: An Analysis of Brazilian Malware Classifiers", IEEE Security & Privacy, 2018. The dataset repository states no licence. | |

Success metrics, fixed before any modelling: **primary ROC AUC**, computed from the model's malware-class probability (`predict_proba[:, 1]`), never from predicted labels; **secondary accuracy** at the frozen threshold 0.5 (`P(malware) >= 0.5` means malware).

The schema and class mapping were checked on load: `src/goodware/data/schema.py` declares all 27 columns with types, and the loader rejects a file whose columns, types or labels do not match. Positive class = malware = 1.

## 2. Data preparation

### 2.1 Group-aware hold-out split, taken first

The first step after download (`scripts/split.py`) takes a stratified 20% hold-out, before any analysis, feature engineering or tuning:

- Method: the first test fold of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `Label`, with groups = `SHA1`.
- Why groups: 50,181 rows but only 43,411 distinct hashes, so 6,770 rows repeat a hash already seen. Rows with the same hash are the same file, and in the development set 99.54% of repeated-hash rows share their group's label (`reports/eda.json`). A random split would put copies of one file on both sides and reward memorisation. Grouping by `SHA1` keeps every copy on one side; `reports/split.json` confirms `groups_in_both_parts: 0`.
- 18 hashes carry both labels in the full file (counted directly on `data/raw/brazilian-malware.csv`; 13 of them fall in the development set, `reports/eda.json`). They are kept and treated as label noise; removing them would mean choosing a "true" label without evidence.

| Part | File | Rows | SHA1 groups | Goodware | Malware | Malware fraction |
|---|---|---|---|---|---|---|
| Development (80%) | `data/dev.csv` | 40,144 | 34,729 | 16,892 | 23,252 | 0.5792 |
| Hold-out (20%) | `data/holdout.csv` | 10,037 | 8,682 | 4,224 | 5,813 | 0.5792 |

After the split, `eval.py` is the only step that reads `data/holdout.csv` to measure the model. Two scripts read it afterwards, and only after the final evaluation: `scripts/check_artifact_parity.py` re-scores it to confirm the deployed artifact reproduces `reports/holdout.json` (section 8), and `scripts/make_samples.py` draws the bundled demo files from hold-out rows, so the files used in the demo are rows the model never saw in training (it refuses to run while `reports/holdout.json` is absent). The data analysis (`scripts/eda.py`) and `train.py` read the development set only.

### 2.2 Data analysis (development set only)

`reports/eda.json` and `reports/figures/` cover distributions by class, missing values, class balance, duplicates and leakage candidates. Findings that shaped the pipeline:

| Finding | Handling |
|---|---|
| No missing values in numeric columns; `Identify` empty in 11,307 of 40,144 rows | Empty `Identify` is its own category level. Upload validation rejects blank numeric cells per row (see 10.3). |
| `Magic`, `PE_TYPE`, `SizeOfOptionalHeader` are constant | Removed inside the pipeline by `VarianceThreshold(0)`, fitted on training folds. |
| Class balance 57.92% malware | Mild; no resampling. `class_weight` options were part of the searches where the library supports them. |
| 2,832 hashes repeat; largest group 197 rows; 13 conflicting groups (38 rows) | Group-aware split and CV (above and section 3). |
| Numeric values up to about 4e9 | Linear model and MLP get `sign(x)·log1p(|x|)` then standardisation; tree models take raw values. |
| `ImportedDlls`, `ImportedSymbols` are token lists (up to 62,052 characters in one development row) | TF-IDF features (section 4). |
| `FirstSeenDate` separates the classes by collection period | Excluded (2.3). |
| `TimeDateStamp` has forged and fixed values (8,524 rows carry the fixed 1992 Borland value) | Kept: it is set by the linker, so it is a property of the file, though noisy. Its best single cut-off reaches only 0.6438 accuracy. |

### 2.3 `FirstSeenDate` excluded, with the comparison run

`FirstSeenDate` records when a sample was collected, not anything about the file. In the development set all malware is dated 2013-01-02 to 2019-07-08 while goodware spans 1970 to 2100; a single date cut-off alone reaches 0.7893 accuracy against a 0.5792 majority baseline. A model using it would learn the collection schedule of this dataset, which says nothing about a new file.

One comparison run was made and reported, never selectable: the tuned LightGBM configuration on the same folds, with and without the date (`cv_results.json → first_seen_date_comparison`).

| LightGBM, same folds | CV AUC (mean ± SD) | CV accuracy (mean ± SD) |
|---|---|---|
| Without `FirstSeenDate` (used) | 0.99724 ± 0.00118 | 0.97541 ± 0.00906 |
| With `FirstSeenDate` (comparison only) | 0.99958 ± 0.00026 | 0.99180 ± 0.00590 |

The date adds 0.0023 AUC and 0.0164 accuracy. That gain is the leakage this exclusion avoids, so the reported metrics are lower than they would be with the date.

### 2.4 `SHA1` is not a feature

A hash has no generalisable meaning, but rows sharing a hash nearly always share a label, so a model that saw it could memorise it. `SHA1` is used only as the CV group key and as the stable row identifier in batch and evaluation results. `Label` is never accepted as an input: the record validator rejects it, and a `Label` column in a prediction file is ignored (and reported as ignored).

## 3. Cross-validation protocol

- **Folds**: `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` on the development set, groups = `SHA1`. The same ten folds are used for every model, the feature-set exploration and the `FirstSeenDate` comparison.
- **No leakage inside folds**: every learned step (variance filter, log/scale, one-hot, TF-IDF vocabulary and weights, SVD, early-stopping split) sits inside one scikit-learn `Pipeline`, so it is fitted on the nine training folds and only applied to the validation fold.
- **Early stopping without peeking**: the boosters and the MLP stop on an inner 10% split of each training fold (stratified, identical feature rows kept together), never on the validation fold. Boosters: patience 50 rounds on log loss, at most 3,000 trees for LightGBM and 2,000 for XGBoost and CatBoost. MLP: patience 5 epochs, at most 60.
- **Search**: randomised search per model with a fixed budget and seed 42 (a full grid for the MLP). The configuration with the highest mean CV AUC is that model's result. Budgets were set from timed single fits so the run fitted on one laptop (`cv_results.json → protocol.single_fit_timings_s`).
- **Spread**: SD is the population SD over the 10 folds (`ddof=0`, as scikit-learn's `std_test_score`).
- **Determinism**: all fits are single-threaded with fixed seeds; a repeated Decision Tree search and two fits of the selected XGBoost configuration reproduced their scores exactly (`train.py` docstring; `cv_results.json → protocol.nondeterminism`).
- **Machine**: Apple M1 Max, 10 cores; total wall clock 42,119.6 s (about 11.7 hours, `cv_results.json → wall_clock.total_s`).

## 4. Feature-set choice

Three feature sets were compared on the same folds with two fast models at fixed settings (Logistic Regression `alpha=1.0, l1_ratio=0`; LightGBM 300 trees, learning rate 0.1, 63 leaves):

- `numeric`: numeric PE-header fields only (constants removed);
- `numeric_text`: numeric + `Identify` one-hot (values seen fewer than 20 times pooled; empty is its own level) + TF-IDF of `ImportedDlls` (500-token vocabulary) and `ImportedSymbols` (2,000 tokens), minimum document frequency 5, sublinear term frequency;
- `numeric_text_svd`: as `numeric_text`, with the two TF-IDF blocks reduced to 100 dimensions by `TruncatedSVD`.

| Feature set | Logistic Regression AUC | LightGBM AUC | Average AUC |
|---|---|---|---|
| `numeric` | 0.94061 ± 0.00631 | 0.99637 ± 0.00135 | 0.96849 |
| `numeric_text` | 0.99078 ± 0.00344 | 0.99664 ± 0.00185 | 0.99371 |
| `numeric_text_svd` | 0.98807 ± 0.00457 | 0.99724 ± 0.00094 | 0.99265 |

Rule (written before the run): highest average of the two models' mean AUC; a simpler set within 0.001 AUC of the best is preferred. `numeric_text` won and was used for all seven models.

**Caveat.** The choice is driven by Logistic Regression, which gains 0.05 AUC from the text features. LightGBM on its own preferred `numeric_text_svd` (0.99724 against 0.99664), and its `numeric`-only score is within 0.0003 of `numeric_text`. So for the tree models the text features add little at fixed settings, and the SVD variant might have served the boosters slightly better. I kept one feature set for all models so the model comparison is on equal inputs, and did not re-run the boosters on SVD features after seeing this. It is a judgement call, recorded here rather than hidden.

## 5. Models, search spaces and results

Four baselines (Logistic Regression, Decision Tree, Random Forest, PyTorch MLP) and three additional models (XGBoost, LightGBM, CatBoost), all on `numeric_text`.

### 5.1 Cross-validation results (all seven models)

Mean ± SD over the 10 folds of the selected configuration of each model, sorted by mean CV AUC. Production columns: median of 3 fresh single-threaded processes predicting 1,000 development rows (latency); peak resident memory for loading the pipeline and predicting those rows; joblib (compress=3) size of the pipeline refitted on the whole development set. Measured back to back after all searches (`cv_results.json → table`).

| Rank | Model | Group | CV AUC | CV accuracy | Configs | Latency (ms / 1,000 rows) | Peak RSS (MB) | Artifact (MB) | Refit time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | LightGBM | additional | 0.99724 ± 0.00118 | 0.97541 ± 0.00906 | 40 | 118.9 | 188.9 | 1.78 | 33.97 |
| 2 | XGBoost | additional | 0.99720 ± 0.00119 | 0.97564 ± 0.01001 | 20 | 107.7 | 192.2 | 1.14 | 272.64 |
| 3 | Random Forest | baseline | 0.99658 ± 0.00141 | 0.97038 ± 0.01202 | 36 | 174.2 | 307.1 | 11.05 | 1010.16 |
| 4 | CatBoost | additional | 0.99587 ± 0.00242 | 0.97439 ± 0.01066 | 10 | 74.4 | 216.1 | 0.33 | 413.19 |
| 5 | PyTorch MLP | baseline | 0.99358 ± 0.00308 | 0.96714 ± 0.01121 | 40 | 75.5 | 172.2 | 2.54 | 18.14 |
| 6 | Logistic Regression | baseline | 0.99180 ± 0.00365 | 0.96174 ± 0.01254 | 30 | 70.6 | 168.4 | 0.06 | 4.26 |
| 7 | Decision Tree | baseline | 0.98795 ± 0.00273 | 0.94958 ± 0.01393 | 40 | 70.0 | 170.2 | 0.06 | 1.96 |

Top three by CV AUC: LightGBM, XGBoost, Random Forest. Bottom two: Logistic Regression, Decision Tree.

### 5.2 Search spaces and selected settings

| Model | Space searched | Fixed settings | Selected |
|---|---|---|---|
| Logistic Regression (30, random) | `alpha` loguniform(0.001, 1000); `l1_ratio` {0, 0.5, 1} | max_iter 2000 | alpha 0.1767, l1_ratio 0 (L2) |
| Decision Tree (40, random) | criterion {gini, entropy}; max_depth {None, 6, 8, 10, 12, 16, 24, 32}; min_samples_leaf 1–100; max_features {None, sqrt, 0.1, 0.3}; class_weight {None, balanced}; ccp_alpha {0, 1e-5, 1e-4, 1e-3} | | entropy, max_depth 24, min_samples_leaf 64, max_features 0.3, ccp_alpha 1e-5, class_weight None |
| Random Forest (24 + 12, random) | n_estimators 100–500; max_depth {None, 20, 40}; max_features {sqrt, log2, 0.02, 0.05, 0.1}, extended to {0.05, 0.1, 0.15, 0.2, 0.3}; min_samples_leaf 1–5; class_weight {None, balanced_subsample} | bootstrap | 479 trees, max_features 0.2, min_samples_leaf 3, max_depth None, class_weight None |
| PyTorch MLP (40, full grid) | hidden layers {[64], [128], [256], [256, 128], [512, 256]}; dropout {0.1, 0.3}; learning rate {1e-3, 3e-4}; weight decay {0, 1e-4} | Adam, batch 256, early stopping (patience 5, max 60 epochs) | [256], dropout 0.3, lr 3e-4, weight decay 1e-4 (full refit stopped at epoch 22, best 18) |
| XGBoost (20, random) | learning_rate loguniform(0.03, 0.3); max_depth 3–10; min_child_weight loguniform(0.5, 20); subsample U(0.5, 1); colsample_bytree U(0.2, 1); reg_lambda loguniform(0.1, 20); gamma {0, 0.1, 1} | `hist`, early stopping (max 2,000 trees) | learning_rate 0.0356, max_depth 9, min_child_weight 2.384, subsample 0.647, colsample_bytree 0.437, reg_lambda 0.810, gamma 0 (863 trees on the full refit) |
| LightGBM (40, random) | learning_rate loguniform(0.01, 0.3); num_leaves 15–255; min_child_samples 5–100; subsample U(0.5, 1); colsample_bytree U(0.2, 1); reg_lambda loguniform(0.001, 20) | deterministic, early stopping (max 3,000 trees) | learning_rate 0.0378, num_leaves 118, min_child_samples 54, subsample 0.713, colsample_bytree 0.339, reg_lambda 1.774 (310 trees on the full refit) |
| CatBoost (10, random) | learning_rate loguniform(0.08, 0.3); depth 4–8; l2_leaf_reg loguniform(1, 10) | early stopping (max 2,000 trees) | depth 7, learning_rate 0.146, l2_leaf_reg 2.32 (634 trees on the full refit) |

All searches used seed 42 and the same folds. The number of trees is not searched for the boosters; early stopping on the inner split sets it. Full parameter values for every configuration tried are in `reports/cv_results.json → models`.

Budgets were uneven because fit times were: a single CatBoost fit took about 540–600 s and a Random Forest fit up to about 700 s single-threaded, against 35–60 s for LightGBM. CatBoost's 10 configurations over a 3-parameter space is the thinnest search here, and its rank could move with a larger budget.

**Random Forest extension.** The first 24 Random Forest configurations put the best `max_features` (0.1) on the edge of its range. The search was extended with 12 configurations (sampler seed 43) over `max_features` {0.05, 0.1, 0.15, 0.2, 0.3}, other ranges unchanged, on the same folds; the best of all 36 is reported (it came from the extension: 0.2). This was done after the first checkpoint and before any hold-out data was read.

### 5.3 The superseded first run

The first full run had a two-hour limit and smaller budgets. It was stopped before LightGBM finished and CatBoost started, and rerun with the budgets above. No hold-out data had been read. Its partial results stay in `cv_results.json → protocol.superseded_first_run` for transparency and were not used for anything:

| Model (first run) | Configs | CV AUC | CV accuracy |
|---|---|---|---|
| Logistic Regression | 20 | 0.99173 ± 0.00362 | 0.96378 ± 0.01117 |
| Decision Tree | 20 | 0.98740 ± 0.00265 | 0.94888 ± 0.01617 |
| Random Forest | 12 | 0.99529 ± 0.00204 | 0.96500 ± 0.01263 |
| PyTorch MLP | 6 | 0.99282 ± 0.00449 | 0.96742 ± 0.01067 |
| XGBoost | 16 | 0.99726 ± 0.00126 | 0.97736 ± 0.01030 |
| LightGBM, CatBoost | | not finished / not started | |

### 5.4 Fold-accuracy spread

Fold accuracy varies more than fold AUC (XGBoost: accuracy from 0.9582 to 0.9920). An analysis of XGBoost's out-of-fold predictions on the same folds (`cv_results.json → fold_accuracy_analysis`) shows why: large duplicate groups.

| Fold | Rows | Accuracy | Misclassified | of which in groups > 10 rows | Largest group (rows) | Largest group misclassified | Accuracy counting each SHA1 once |
|---|---|---|---|---|---|---|---|
| 0 | 4015 | 0.9920 | 32 | 0 | 197 | 0 | 0.9912 |
| 1 | 4015 | 0.9818 | 73 | 0 | 135 | 0 | 0.9829 |
| 2 | 4015 | 0.9582 | 168 | 99 | 84 | 84 | 0.9828 |
| 3 | 4014 | 0.9636 | 146 | 94 | 83 | 83 | 0.9869 |
| 4 | 4014 | 0.9826 | 70 | 12 | 82 | 0 | 0.9884 |
| 5 | 4014 | 0.9669 | 133 | 81 | 81 | 81 | 0.9863 |
| 6 | 4014 | 0.9846 | 62 | 26 | 62 | 0 | 0.9921 |
| 7 | 4014 | 0.9731 | 108 | 50 | 45 | 0 | 0.9860 |
| 8 | 4014 | 0.9808 | 77 | 14 | 45 | 0 | 0.9867 |
| 9 | 4015 | 0.9729 | 109 | 36 | 36 | 36 | 0.9855 |

Rows in groups of more than 10 copies are 3.5% of the development set but hold 42.1% of the errors (412 of 978). When one such group is misclassified, every copy counts as an error: in folds 2, 3 and 5 a single group of 81–84 identical rows was wholly wrong. Counting each hash once, fold accuracy is 0.98687 ± 0.00289 instead of 0.97564 ± 0.01001. The row-level SD is therefore mostly the luck of where large groups fall, not model instability; it also means accuracy differences between models smaller than about 0.01 are not meaningful.

## 6. Model selection

### 6.1 Rule

Written in `train.py → select()` and stored in `reports/selection.json`:

1. Highest mean CV AUC. Models within 0.001 of it are near-tied.
2. Among near-tied models, highest mean CV accuracy; models within 0.001 of it stay tied.
3. Remaining ties are broken by production cost on a 512 MB host: drop any model whose peak RSS exceeds 350 MB; then lowest peak RSS, with differences under 10 MB counting as equal; then lowest latency, with differences under 10% counting as equal; then smallest artifact.

### 6.2 Outcome

| Step | Result |
|---|---|
| 1. AUC | LightGBM 0.99724 is highest; XGBoost (0.99720) and Random Forest (0.99658) are within 0.001: three-way near tie. |
| 2. Accuracy | XGBoost 0.97564, LightGBM 0.97541, Random Forest 0.97038: Random Forest drops out; LightGBM and XGBoost stay tied (0.00022 apart). |
| 3a. Memory | LightGBM 188.9 MB, XGBoost 192.2 MB: 3.3 MB apart, counted as equal. |
| 3b. Latency | XGBoost 107.7 ms, LightGBM 118.9 ms per 1,000 rows: LightGBM is 10.4% slower, more than the 10% margin. **XGBoost selected.** |
| 3c. Artifact size | Not reached. Had latency counted as equal, XGBoost (1.14 MB) would still win over LightGBM (1.78 MB), so the outcome does not depend on the latency margin. |

### 6.3 What this selection does and does not show

XGBoost and LightGBM are statistically indistinguishable on this data. Their mean AUCs differ by 0.00004 and their accuracies by 0.00022, while the fold-to-fold SDs are about 0.0012 (AUC) and 0.009–0.010 (accuracy). Either model would be a defensible choice; the decision rests on production cost, and there the margin is small too (about 11 ms per 1,000 rows). XGBoost is also the smaller artifact (1.14 MB against 1.78 MB). I do not claim XGBoost is the better classifier.

### 6.4 The tie-break rule was revised once, after CV and before the hold-out

The full account, from the files and `git log`:

1. **Written intent, before any training.** The design spec (`docs/superpowers/specs/2026-12-18-goodware-design.md`, committed in `4f0e978` and confirmed unchanged in `4d2691a`, 2026-12-18 20:10, before the first training code in `a738f09`) says near-ties are "resolved by accuracy, then by inference speed, memory and artifact size on a 512 MB host".
2. **First implementation.** The code (`train.py → select()`, introduced in `a738f09` and still in `13325fc`) used a different order: memory first, grouped into fixed 10 MB buckets by floor division, then latency, then artifact size. With the per-search measurements (LightGBM 186.9 MB, XGBoost 191.5 MB) the 4.6 MB difference fell across a bucket edge (18 against 19), so this rule would have selected **LightGBM** on memory, although the code's own comment said differences under 10 MB count as equal. The back-to-back re-measurement (188.9 against 192.2 MB) falls across the same edge.
3. **Revision** (`9c57068`, 2026-12-19 07:14; `reports/selection.json → rule_revisions`). Buckets were replaced by margins: peak RSS within 10 MB of the lowest counts as equal, latency within 10% of the fastest counts as equal, then the smallest artifact. Production costs were re-measured for all seven models back to back (`train.py --step measure`), because the per-search measurements had been taken under different machine conditions (heavy memory pressure during the CatBoost search).

Under the spec's order (speed before memory) XGBoost is selected, because it is faster. Under the revised rule XGBoost is selected whatever the latency margin: memory is a tie (3.3 MB apart); if latency is not a tie XGBoost wins on speed, and if it were, the artifact size (1.14 MB against 1.78 MB) decides for XGBoost. Only the code's first bucket rule picks LightGBM.

The revision was made after the CV results and the latency and memory measurements were known, and before any hold-out data was read (section 6.5). A rule changed after seeing results is a researcher degree of freedom, so I state it plainly. Its effect is limited: the revised rule agrees with the order written in the spec before training, and the two candidates are a statistical tie on AUC and accuracy (section 6.3), so the choice between them does not affect the performance claim.

### 6.5 Commit order (evidence that the selection was frozen first)

From `git log`, all on 2026-12-19 (UTC−8):

| Time | Commit | What |
|---|---|---|
| 07:14:25 | `9c57068` | Tie-break rule revision and the `measure` step (`train.py`) |
| 07:14:42 | `4a5f09a` | First frozen selection: XGBoost (`reports/selection.json`) |
| 07:26:31 | `e1bfacc` | Random Forest extension and fold-accuracy analysis steps |
| 10:23:52 | `02758cd` | Selection regenerated after the extension; unchanged (XGBoost, same settings, threshold 0.5) |
| 10:28:38 | `0aa7ae1` | Hold-out evaluation (`reports/holdout.json`, scored 10:28:33) and production artifact |

`reports/holdout.json` records `selection_commit: 02758cd…`, and `eval.py` refuses to run without a committed `reports/selection.json`. Git history shows the order of commits; it cannot by itself prove that nobody opened the hold-out file outside the scripts. The scripts are the only code that reads it, and none ran before `0aa7ae1`.

### 6.6 Frozen before testing

`reports/selection.json` fixes the feature set (`numeric_text`), the XGBoost hyperparameters above, seed 42, early-stopping settings and the threshold 0.5 (not tuned). Class mapping: 0 = goodware, 1 = malware.

## 7. Hold-out evaluation

`eval.py` refits the frozen pipeline on the whole development set (40,144 rows; 863 trees after early stopping) and scores `data/holdout.csv` once. The results were not used to change anything.

| Metric | Hold-out (n = 10,037) | XGBoost CV (for comparison) |
|---|---|---|
| ROC AUC (from P(malware)) | **0.99742** | 0.99720 ± 0.00119 |
| Accuracy (threshold 0.5) | **0.97669** | 0.97564 ± 0.01001 |

Confusion matrix (rows = true class, columns = predicted class; positive class = malware):

| | Predicted goodware (0) | Predicted malware (1) |
|---|---|---|
| **True goodware (0)**, 4,224 rows | TN 4177 | FP 47 |
| **True malware (1)**, 5,813 rows | FN 187 | TP 5626 |

The hold-out results sit inside the CV range. Errors lean towards false negatives (187 malware rows predicted goodware against 47 goodware rows predicted malware) at the untuned 0.5 threshold; for a security use the threshold would be a deployment decision (section 13).

## 8. Production artifact and Docker parity

| Item | Value |
|---|---|
| Files | `models/production.joblib` (fitted scikit-learn `Pipeline`, joblib compress=3) and `models/production.json` (metadata) |
| Model version | `goodware-xgboost-2026.12.19-c8f5146d` |
| Artifact SHA-256 | `c8f5146dddbb28c5a7fa776bda3300cc7f018550c9195ae1c130a8cf210247be` (1,137,723 bytes) |
| Threshold | 0.5, frozen; `P(malware) >= 0.5` means malware |
| Metadata | feature schema (27 inputs, type, role, whether empty is allowed), columns used, columns dropped by the variance filter, class mapping, hyperparameters, seed, dataset and hold-out checksums, training-code commit, library versions |

**Loading.** At start-up the app calls `goodware.ml.artifact.load_production()`, which checks the joblib file's SHA-256 against `production.json` and refuses to start on a mismatch. Inference uses the same `Pipeline` object that was scored on the hold-out, so preprocessing and class mapping are identical by construction. `eval.py` also checked that the reloaded artifact reproduces the in-memory scores exactly on 2,000 development rows.

**Parity in the production base image** (`make parity`, `reports/parity.json`): the committed artifact was loaded in `python:3.12-slim` on linux/amd64 with only `requirements.txt` installed (no PyTorch, no training libraries) and scored the hold-out again.

| Check | Result |
|---|---|
| AUC | 0.99742 (absolute difference 0.0, tolerance 1e-6) |
| Accuracy | 0.97669 (equal) |
| Confusion matrix | equal |
| Sum of 10,037 scores | differs by 0.000127 from macOS (float rounding across platforms) |
| Peak memory | 223.0 MB after loading the artifact; 321.3 MB after parsing the whole hold-out CSV and predicting |

The development machine is macOS arm64; the service runs on Linux x86_64. Parity shows the same metrics on both.

## 9. Agent design

### 9.1 Architecture

```mermaid
flowchart LR
    U[Browser: chat page] -- "message + file ids" --> W[Flask app<br/>routes.py]
    U -- "CSV upload / pasted record" --> W
    W -- "validate, store" --> S[(Session store<br/>per-session directory:<br/>uploads, results, history)]
    W -- run_turn --> A[Agent loop<br/>agent.py]
    A -- "system prompt, tool schemas,<br/>history, context block<br/>(ids and summaries only)" --> L[Claude Sonnet 5.5<br/>Anthropic Messages API]
    L -- "tool_use blocks" --> A
    A -- dispatch --> D[ToolDispatcher<br/>registry.py:<br/>schema check, fault switch]
    D --> T[Tools<br/>functions.py]
    T -- "predict_proba / predict" --> M[Production pipeline<br/>XGBoost on numeric_text<br/>models/production.joblib]
    T -- "full result + per-row CSV" --> S
    T -- "bounded summary<br/>(~4 KB)" --> A
    A -- "reply, activity record,<br/>code-written notices" --> W
    W -- "JSON turn; /results/&lt;id&gt; pages and CSV" --> U
```

The language model never sees file contents and never produces a classification. It chooses tools and arguments and writes the reply; every class, score, count and metric comes from the production pipeline in code.

### 9.2 Why a hand-written loop

The brief does not require a framework, and the loop needed here is small: call the model, run the requested tools, send the results back, repeat. Writing it directly (`src/goodware/agent/agent.py`, about 430 lines including the activity record) gave four things that mattered more than framework features:

- **Control over limits and failure handling**: tool-call cap, turn timeout, daily cap, and app-written notices that the model cannot suppress.
- **A history that is always valid for the API**: every `tool_use` keeps its `tool_result`, thinking blocks are returned unchanged, and trimming cuts only at turn boundaries (`history.py`).
- **Deterministic tests**: the loop talks to a two-method `ChatModel` interface; tests use `ScriptedChatModel` to replay exact model responses, so CI checks dispatch, both conditional branches and failure behaviour without a network call.
- **Fewer moving parts** to audit for a security-relevant app.

### 9.3 Turn flow

For one user message (`Agent.run_turn`):

1. Load the session's history (trimmed to 60 messages at turn boundaries if longer) and append the user turn: a code-generated context block (ids and one-line summaries of attached and earlier files, names of built-in examples) followed by the user's text.
2. Call the model with the system prompt (`prompt.py`, constant so it can be cached) and the four tool definitions.
3. If the model asks for tools, validate and run each call in order, send all results back in one message, and call the model again. Each model response is one step; every activity entry records its `model_step`, shown as a "step N" label in the UI.
4. Stop when the model answers without a tool call, or on a limit or error.
5. Save the history, append the activity record, and return the reply, the activity list, the result ids, and any notices.

### 9.4 Tools and schemas

Defined once in `src/goodware/tools/registry.py → TOOL_SPECS`, which drives both the definitions sent to the model and the server-side argument check, so the two cannot drift. Three tools are declared `strict: true`; `predict_record` is not strict, so that a record with missing or misspelt fields reaches the schema validator and is reported back instead of the model being forced to invent the missing values.

| Tool (brief's name) | Arguments | Behaviour | Returns to the model |
|---|---|---|---|
| `predict_record` (Single Record Prediction Tool) | exactly one of `record` (object with the 27 inputs) or `record_ref` (`example:<name>` or `file:<file_id>#<row>`, 1-based) | Validates names, types and permitted empties against the saved schema; rejects `Label`; scores one row | `source`, `sha1`, `predicted_class`, `predicted_code`, `malware_score`, `threshold`, `model_version`, `result_id`, a note that the score is not calibrated |
| `predict_batch` (Batch Prediction Tool) | `file_id` (required) | Validates the file, scores valid rows in 500-row chunks, keeps invalid rows with a reason | `counts` {malware, goodware, invalid, total}, first 5 rows, up to 10 invalid rows with reasons, `result_id`, `download_path`, invalid-row policy |
| `evaluate_labeled` (Labeled Data Evaluation Tool) | `file_id` (required), `min_accuracy` (optional; 0–1 is a fraction, above 1 up to 100 a percentage) | Requires a `Label` column (0/1); computes confusion counts, accuracy and AUC in code | `samples` {total, evaluated, invalid}, up to 10 invalid rows with reasons, true class counts, class mapping, named confusion matrix and tn/fp/fn/tp, `accuracy`, `auc` or `null` with `auc_undefined_reason`, `min_accuracy`, `meets_min_accuracy`, `result_id`, `download_path` |
| `get_result` (follow-ups) | `result_id` (required); filters `predicted_class`, `outcome` (true/false positive/negative), `status` (valid/invalid), `row_numbers`; `limit` 1–50 (default 20) | Reads a stored result of this session; filters combine with AND | `total_matches`, up to `limit` rows, the stored summary (capped at 6,000 bytes) |

Rules that apply to every tool:

- Every row in batch and evaluation results carries its 1-based row number and `SHA1`. An invalid row is never dropped: it stays in the table with `status: invalid` and a reason naming the column, and is counted.
- Full results (summary JSON and per-row CSV) are stored under the session. The model gets a bounded summary (about 4 KB or less); the user gets the full table at `/results/<result_id>` (filterable, 50 rows per page) and as CSV at `/results/<result_id>.csv`.
- `malware_score` is described everywhere as the model's score, not a calibrated confidence (no calibration was done).
- There is no explanation tool. The system prompt tells the model to say that the output does not establish feature-level causes.

### 9.5 Keeping the conditional task faithful

The brief's third task: evaluate a labeled file, and classify an unlabeled record only if accuracy meets a user-given minimum.

- **The comparison is computed in code.** `evaluate_labeled` takes the user's `min_accuracy` and returns `meets_min_accuracy`, computed as `correct / evaluated >= minimum` with exact fractions (`tools/metrics.py → meets_minimum`), so 0.98 against 98% has no float rounding edge. The model does not compare numbers itself.
- **The decision and the second call are the model's**, as the brief requires, and both appear in the activity record. The system prompt states the procedure: call `evaluate_labeled` with the minimum, report the results, call `predict_record` only if `meets_min_accuracy` is true, and never in the same step as the evaluation.
- **The separate step is enforced in code, not only asked for.** If one model response asks for `evaluate_labeled` together with `predict_record` or `predict_batch`, the loop runs the evaluation and does not run the prediction: that call gets the coded error `same_step_as_evaluation`, telling the model to read the evaluation result first and, if the user's condition is met (or there was none), to request the prediction in its next step. The activity record shows the held-back call with status `refused` and its step number, and the later prediction with a higher step number.
- **How a held-back call affects the turn status** (`agent.py` docstring). Nothing failed, so a refused call is not a tool failure: it does not set the status to `tool_error`, does not count towards the per-message tool-call limit, and needs no notice when the model then proceeds correctly. If no prediction follows later in the same turn, the app adds a notice that the held-back prediction was not run, while the status stays `ok`, because withholding may be exactly right when the minimum was not met. I chose this as the least surprising outcome: a red "tool failed" status would flag a turn in which the user got the correct answer.
- **No prediction after a failed evaluation.** If `evaluate_labeled` fails (and its one permitted retry, if made, fails too) or returns no accuracy, the prompt forbids the prediction, and the failure notice (9.6) is shown regardless.
- **Ambiguity gets a question.** No file, several candidate files, no minimum, or no record to classify: the model asks one short question and calls no tool. The live evaluation's `clarification` scenario checks this with the real model; it also accepts an `evaluate_labeled` call without a minimum first, because evaluating was requested and is harmless, but never a prediction or an invented minimum.

With the bundled `samples/labeled_eval.csv` the model scores 491 of 500 correct, so a 98% minimum permits the prediction and 99% withholds it. Both outcomes are tested with a scripted model in CI (`tests/test_agent_loop.py`) and with the real model in [agent-evaluation.md](agent-evaluation.md) (scenarios 3, 4 and 10; the live run passed 10/10 scenarios and 91/91 checks). Screenshots from the deployed app: [the evaluation card](docs/screenshots/04a-conditional-met-evaluation-card.png), [the step 1 / step 2 labels](docs/screenshots/04b-conditional-met-steps.png) and [the withheld prediction](docs/screenshots/05-conditional-withheld.png).

### 9.6 Errors and notices

- The dispatcher never raises. Unknown tool, bad arguments, invalid file or record, missing labels, no valid rows, an out-of-range row, and unexpected exceptions all become `{"ok": false, "error": {code, message}}` results, sent to the model with `is_error: true`.
- The app, not the model, writes a notice for every failed call ("1 tool call failed: evaluate_labeled (missing_label: …). No result was produced for this call."). The UI shows it beside the reply, so a failure stays visible even if the model's wording were wrong. Tests assert that no success is reported for a failed call.
- The prompt allows at most one retry of a failed call: with corrected arguments when the agent's own arguments caused the error, or unchanged after an internal failure. If the retry fails too, the agent stops and reports. Whenever any call failed in the turn, the reply must say so and give the error message, even if a retry then succeeded, and must say that the result comes from the retry. The turn status stays `tool_error` and the notice is still shown, so a recovered failure is never silent. One retry of a transient failure spares the user a resend; more retries would hide a persistent fault and spend the tool-call budget.
- Model errors (timeout, connection, rate limit, overload, refusal, spend limit, missing key) are mapped to short user-safe messages (`chat_model.py → _classify`); the turn ends with status `model_error` and any tool results already produced stay valid.
- A truncated tool call (`max_tokens` while asking for a tool) is never run or stored.
- A token-guarded route, `POST /api/admin/fault` with header `X-Admin-Token`, makes the next tool call in that session fail with `tool_failure`. It exists for the required failure scenario and answers 404 when `ADMIN_TOKEN` is unset or wrong.

### 9.7 Limits and cost controls

| Limit | Default | Where |
|---|---|---|
| Tool calls per user message | 8; then one final model call with tools disabled to report what was done | `AgentConfig`, `AGENT_MAX_TOOL_CALLS` |
| Turn time | 120 s, checked before each model call | `AGENT_TURN_TIMEOUT_SECONDS` |
| Model request timeout / retries | 45 s / 1 SDK retry | `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` |
| Output tokens per model call | 16,000 | `LLM_MAX_TOKENS` |
| Model calls per UTC day, whole app | 400, persisted on disk so a restart does not reset it | `AGENT_DAILY_CALL_CAP` |
| History kept per session | 60 messages, trimmed at turn boundaries | `AGENT_MAX_HISTORY_MESSAGES` |
| Message length / attachments | 8,000 characters / 5 files per message | `MAX_MESSAGE_CHARS` |

Spend is bounded three ways: the daily call cap in the app, a spending limit on the API key's workspace (set by the author in the Anthropic Console; the app maps a spend-limit error to a clear message), and short tool summaries instead of file contents. Prompt caching is on for the constant system prompt and tools.

### 9.8 AI model choice

The agent uses **Claude Sonnet 5.5** (`claude-sonnet-5-5`) through the Anthropic Messages API, with effort `medium`, adaptive thinking left at its default, and no sampling parameters. The model id and effort are environment variables.

Reasons, and where they are judgement rather than measurement:

- The task is tool selection, argument filling and faithful reporting over short JSON summaries. It needs reliable tool use and instruction following, not the largest model. A Sonnet-class model is cheaper and faster per turn than an Opus-class one, which matters with a $50 project budget and a 120 s turn limit on a 0.1-CPU host.
- `medium` effort is the default level. Higher effort adds latency and tokens per turn; lower effort risks skipped steps in the two-step conditional task. I did not run a comparison across effort levels; the live scenarios in [agent-evaluation.md](agent-evaluation.md) are the check that `medium` is sufficient (10/10 scenarios and 91/91 checks passed on the deployed build, after the trial-run fixes described there).
- The Anthropic SDK supports strict tool schemas, prompt caching and structured stop reasons (refusal, pause, max tokens), which the loop handles explicitly.

## 10. Web application, security and limits

### 10.1 Application

Flask app factory (`src/goodware/web/app.py`), server-rendered templates with vanilla JavaScript, run by gunicorn with one worker and 8 threads (one process so the rate limiter, session locks and daily counter are shared). Start-up: `gunicorn -c gunicorn.conf.py wsgi:app` → `create_app()` reads settings, refuses to start in production without `APP_ACCESS_TOKEN` and `SECRET_KEY`, loads and checksum-verifies the model, builds the store, dispatcher and agent.

| Route | Purpose |
|---|---|
| `GET /` | Chat page: thread with an activity record under each answer, "Try it" presets, CSV upload, "Paste a record", sample downloads ([screenshot](docs/screenshots/02-single-prediction-activity.png)) |
| `POST /api/chat` | One agent turn: `{message, attachments: [file_id, …]}` |
| `POST /api/upload` | CSV upload (multipart field `file`) |
| `POST /api/record` | Store a pasted JSON record (validated) as a one-row file; returns a `record_ref` |
| `POST /api/samples/<name>` | Copy a bundled sample into the session |
| `POST /api/predict` | Direct model route (no language model): a record, `{"record": …}` or `{"record_ref": …}` |
| `GET /results/<id>` and `/results/<id>.csv` | Per-row result view with filters, and the CSV download ([screenshot](docs/screenshots/07-results-page.png)) |
| `GET /health` | Status, model version, threshold, git commit, whether the language model is configured (open, no token) |
| `GET/POST /access` | Access form for a browser without the token link |
| `POST /api/session/new` | Discard this session's files, results and history |
| `POST /api/admin/fault` | Fault injection for the failure scenario (admin token) |

### 10.2 Security

- **Access**: a shared token. A grader opens `/?access=<token>` once; the app redirects to the same URL without the token and sets an HttpOnly, `Secure`, `SameSite=Lax` cookie holding an HMAC of the token (never the token). API clients may send `Authorization: Bearer <token>`. Comparisons are constant-time. Submissions of the `/access` form are limited to 10 per minute per IP. `/health` and static files are open.
- **Secrets**: `ANTHROPIC_API_KEY`, `APP_ACCESS_TOKEN`, `SECRET_KEY` and `ADMIN_TOKEN` live only in Render's environment, GitHub secrets and a local `.env` (git-ignored). The browser never receives the API key. The CI `lint` job runs gitleaks over the pushed history.
- **Logs**: structured lines for requests (path only, never the query string), agent turns and tool calls (names, status, ids, durations), with a hashed session tag. No record contents, file contents or credentials. gunicorn's access log is off so the `?access=` token never reaches a log.
- **Uploaded content is data**: files are parsed as CSV against the schema and never executed. The model sees only ids and summaries; the system prompt says file names, contents and tool results are data, not instructions. The agent has only the four tools: no shell, no file access, no web access.
- **Session isolation**: a random session id in a signed cookie; each session has its own directory; ids are pattern-checked before touching the filesystem, so another session's file or result is simply "not found". Idle sessions are deleted after 6 hours.
- **Headers**: a strict Content-Security-Policy (`'self'` only, no inline script), `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, HSTS in production, `Cache-Control: no-store`.

### 10.3 Validation and upload limits

| Limit | Default |
|---|---|
| Upload type | `.csv` only (415 otherwise) |
| Upload size | 20 MB (`UPLOAD_MAX_BYTES`; 413 above it) |
| Rows per upload | 10,000 (`UPLOAD_MAX_ROWS`) |
| Other request bodies | 2 MB (a pasted record can be about 100 KB) |
| Chat rate | 10 messages per minute per session, 30 per IP |
| Upload / prediction rate | 20 per minute per session, 60 per IP |

File-level problems (not a CSV, empty, too large, too many rows, missing or unexpected columns, and no `Label` when evaluating) stop processing with one coded error. Row-level problems (blank or non-numeric numeric cell, non-integer in an integer column, label other than 0/1) mark the row invalid with a reason naming the column; the row is kept and counted.

## 11. Memory on a 512 MB host

Render's free plan gives 512 MB of RAM. Importing the runtime libraries and loading the model alone takes about 220 MB (parity run: 223.0 MB peak after loading the artifact in a plain Python process). During container testing, a 19.5 MB, 6,013-row labeled upload followed by `evaluate_labeled` peaked at about 500 MiB, and in a fresh container limited to 512 MB with no swap the image built before the fix (commit `5f4b83d`) was killed for running out of memory on the second such session. Nothing was being kept: the peak came from short-lived allocations and allocator behaviour. The fix (`3cc53ee`, `src/goodware/tools/memory.py`):

- Parse uploads from bytes through a `TextIOWrapper` instead of decoding the whole file into a Python string first (that copy alone was about 80 MB).
- Run inference in 500-row chunks; every pipeline step works row by row, so scores are identical to one call over all rows.
- Run uploads and tool calls one at a time per process (`heavy_call`), then `gc.collect()` and glibc `malloc_trim(0)` to return freed memory.
- `MALLOC_ARENA_MAX=2` in the Dockerfile, so gunicorn threads do not each keep their own heap high-water mark.

`scripts/memory_soak.py` reproduces the case against the production image under a 512 MB limit: an HTTP phase (upload and file-row prediction per session, sequential and two concurrent) and a dispatch phase (upload, `evaluate_labeled` and `predict_batch`, sequential and two concurrent), sampling container memory every 50 ms and checking that metrics are identical across runs. After the fix, `python scripts/memory_soak.py --phase both --out reports/memory_soak.json` against the production image (built from `76cc8dd`, 512 MB limit, no swap) ran eight sequential sessions and two rounds of two concurrent sessions in each phase without an OOM kill, and every evaluation returned identical metrics. HTTP phase: per-session peaks 334.5–361.7 MiB, settling at 316.9–324.7 MiB; two concurrent sessions peaked at 382.5 MiB. Dispatch phase (model loaded, about 186 MiB at rest): per-session peaks 245.7–296.5 MiB, settling at 211.7–241.6 MiB; two concurrent sessions peaked at 299.3 MiB. The overall peak was 382.5 MiB, under the script's 400 MiB pass threshold and about 130 MiB below the limit. The settled level creeps up by about 1–3 MiB per session, which this run is too short to separate from allocator noise. Per-step figures are in [`reports/memory_soak.json`](reports/memory_soak.json). The serialisation in `heavy_call` means concurrent large requests wait for each other; that is the price of staying inside 512 MB.

## 12. Testing and CI/CD

Tests (`tests/`, run with `make test`; `make cov` adds an 87% line-coverage floor on the `goodware` package):

| Kind | What is covered | Main files |
|---|---|---|
| Unit | schema and record validation (missing, unexpected, mistyped fields, `Label` rejected), CSV validation per row, split grouping, feature pipelines, metrics against hand-computed values, class mapping, `min_accuracy` parsing and exact comparison, artifact save/load and checksum, selection rule | `test_schema.py`, `test_validation.py`, `test_split.py`, `test_ml_*.py`, `test_tools_*.py` |
| Integration | `/api/predict`, upload, batch prediction, labeled evaluation, result pages and CSV, access gate, rate limits, an agent request through `/api/chat` | `test_web_api.py`, `test_web_access.py`, `test_web_chat.py` |
| Agent (scripted model) | tool dispatch, argument validation, result handling, both conditional branches, tool-call limit, model errors, tool failure with the assertion that no success is reported for the failed call, history validity | `test_agent_loop.py`, `test_agent_model_and_history.py` |
| Required cases | malformed and missing features, missing labels, single-class file (AUC `null` with reason), tool failure | across the files above |
| Deployment scripts | Render deploy, provisioning and smoke test against a stubbed HTTP layer | `test_deploy_scripts.py` |
| Documentation | numbers in these documents equal the JSON reports and code defaults; links resolve | `test_docs_consistency.py` |

**Pipeline** (`.github/workflows/ci.yml`): `lint` (ruff check and format, gitleaks) → `test` (`make cov`) → `docker` (build the production image, run it with a 512 MB limit, check `/health`, the access gate and one prediction) → `deploy` → `smoke`.

- `deploy` runs only on a push to `main` and only if `lint`, `test` and `docker` all succeeded for that commit (`needs: [lint, test, docker]`, `if: success() && …`). It asks the Render API to deploy that exact commit and waits until `/health` reports it.
- `smoke` runs after `deploy`: `/health` must report the deployed commit and model version, `/api/predict` without a token must get 401, and a token-authenticated prediction of the example record must succeed. The outcome is written to the run summary.
- Render auto-deploy is off (`render.yaml → autoDeployTrigger: "off"`, enforced by `scripts/provision_render.py`), so the `deploy` job is the only path to the live service.
- Pull requests run lint, test and docker; documentation-only changes (`**.md`, `docs/**`) do not trigger the workflow, to keep Actions usage light.

**Evidence that the gate works** ([docs/evidence/ci-gate.md](docs/evidence/ci-gate.md), with the run links, a JSON capture of the job results and screenshots): a deliberately failing test (commit `334469e`, run 50532092660) failed `test`, so `docker`, `deploy` and `smoke` were skipped and the live `/health` kept reporting the previous commit `5162e54`; an earlier deliberate failure was caught one job sooner, in `lint`. The revert (`2186e85`, run 50532394352) passed all five jobs and was deployed and smoke-tested.

## 13. Limitations and next steps

**Data and model**

- The dataset is from one collection effort (Brazil, samples first seen 2013–2019 for malware). Performance on newer or differently sourced software is unknown, and static header features can be evaded by packing or padding.
- The hold-out shares the collection period with training, so it measures in-distribution performance only. A time-based split was not possible without using the leaky `FirstSeenDate` as a split key in a way that confounds class and time.
- The threshold is the untuned 0.5. The hold-out has four times as many false negatives as false positives; a deployment would choose the threshold for its own cost of a missed malware sample, on separate data.
- Scores are uncalibrated. No calibration was done, and the app says so.
- XGBoost and LightGBM are tied; the selection between them rests on production cost (an 11 ms latency difference, and a smaller artifact) under a rule revised after CV (section 6.4). CatBoost had the smallest search budget.
- The feature set was chosen with two fast models; the boosters might do slightly better on the SVD variant (section 4).
- Hyperparameter search and the reported CV results use the same ten folds (no nested CV), so each model's best CV score is slightly optimistic; the hold-out estimate (section 7) is unaffected, because the hold-out took no part in the search.

**Agent and app**

- There is no explanation tool, so the agent cannot say why a record was classified as it was.
- The language model can still word a reply badly even when tools return the right numbers. Code-written notices, quoted `result_id`s and the activity record make that checkable, but the reply text itself is not verified at run time; the live evaluation checks it after the fact.
- Free-tier disk is ephemeral: a restart or redeploy loses all sessions, uploads and results. Rate limits are in memory and reset on restart (the daily cap does not).
- One worker and serialised heavy calls: two large files from different users are processed one after the other.
- Render's free plan sleeps after 15 idle minutes. An in-process self-ping of `/health` (`KEEP_ALIVE_URL`) is meant to prevent that; if the service does sleep, the first request waits for it to start (see [deployed.md](deployed.md)).

**Next steps, if this were to continue**

1. A model-explanation tool (for example per-prediction SHAP values from XGBoost) so the agent can answer "why" from evidence.
2. Threshold selection and probability calibration on a separate validation split, with the cost of false negatives stated.
3. Evaluation on a later or external dataset to measure drift.
4. Persistent storage for sessions and results, and a shared rate limiter if more than one worker is needed.
5. Automated checking of numbers in the agent's reply against the turn's tool results at run time, not only in the offline evaluation.
