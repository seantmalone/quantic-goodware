# AI tooling used to build this project

This note describes how AI coding tools were used to build the repository, what was checked independently, and what worked well or poorly. These development tools are separate from the AI model inside the deployed agent (Claude Sonnet 5.5, see [evaluation-and-design.md, section 9.8](evaluation-and-design.md#98-ai-model-choice)).

## Tools and roles

All development was done with **Claude Code** (Anthropic's command-line coding agent), using three tiers of model, as set out in [CLAUDE.md](CLAUDE.md):

| Role | Model | Used for |
|---|---|---|
| Main session | Claude Fable 5.2 | Planning, the design spec (`docs/superpowers/specs/`), choosing between options, reviewing every subagent's output, deciding whether a phase was done |
| Implementation subagents | Claude Opus 5.5 | One self-contained task per dispatch: data scripts, feature pipelines and training, tools, agent loop, Flask app, Docker and CI, deploy scripts, documentation |
| Routine subagents | Claude Sonnet or Haiku | Running builds, tests, training and evaluation jobs, deploys, log and file lookups |

Commits made by these sessions carry a `Co-Authored-By` trailer naming the model.

The work followed the spec's phases (skeleton, data, training and selection, tools, agent, web app, deployment, live evaluation, deliverables). Each phase was implemented from a written brief, its checks were run separately, and the result was reviewed before the next phase started.

## What the author decided

The author set the scope and confirmed the design decisions recorded in the spec on 2026-12-18: solo project, Claude Sonnet 5.5 as the agent model with a $50 spending ceiling, a shared-token link for access, Render's free tier with auto-deploy off, `FirstSeenDate` excluded, `SHA1` used as a group key rather than a feature, and light use of metered GitHub Actions minutes. The author sets the spending limit on the API key, holds the deployment secrets and records the video. The repository was made public on 2026-12-19 so that the free Render service could build from it without a GitHub connection; no API keys or provider credentials are in the repository or its history (gitleaks runs in CI). The one credential in the repository is the shared demo access token in the live link in [README.md](README.md) and [deployed.md](deployed.md), published deliberately so that graders can open the app; what it allows is bounded by the rate limits and the daily AI-model call cap, and it is rotated after grading.

## What was checked independently of the code that produced it

- **Reproducibility**: repeated fits reproduced their CV scores exactly; the committed artifact was re-scored in a clean `python:3.12-slim` container on a different architecture with only the runtime requirements (`reports/parity.json`: same AUC, accuracy and confusion matrix).
- **Leakage**: the split report asserts that no `SHA1` group is in both parts; the hold-out file's checksum is recorded with the evaluation; commit order shows the selection was frozen before the hold-out was scored ([evaluation-and-design.md, section 6.5](evaluation-and-design.md#65-commit-order-evidence-that-the-selection-was-frozen-first)).
- **Agent behaviour**: deterministic tests with a scripted model in CI, and a separate live run against the deployed app with the real model whose checks compare every number in the reply with the tool output ([agent-evaluation.md](agent-evaluation.md): 10/10 scenarios, 91/91 checks).
- **Deployment gate**: deliberately failing commits were pushed to show that a red job stops the deploy ([docs/evidence/ci-gate.md](docs/evidence/ci-gate.md)).
- **Documents**: `scripts/check_docs.py` compares the numbers quoted in these documents with `reports/*.json`, `models/production.json` and the code defaults, and checks that links resolve.
- **Deployment**: the container check and post-deployment smoke test run in CI on every deployable commit.

## What worked well

- Writing a short spec first and handing each subagent one self-contained task kept changes reviewable and the parts consistent.
- Review between phases caught real defects before they shipped, for example: the code's first production tie-break grouped memory into fixed 10 MB buckets, contrary to its stated intent, and would have picked LightGBM on a bucket edge; the spec's pre-training order and the revised rule both pick XGBoost (`9c57068`, documented in [evaluation-and-design.md, section 6.4](evaluation-and-design.md#64-the-tie-break-rule-was-revised-once-after-cv-and-before-the-hold-out)); templates and static files were missing from a non-editable install (`92d247e`); a tool-failure notice repeated its own wording (`38ab945`).
- Delegating long jobs (the roughly 12-hour training run, container builds) to cheaper models kept the main session free for decisions.

## What worked poorly

- **Training budgets.** The first training run was planned under a two-hour limit with small search budgets; it had to be stopped and rerun with budgets set from timed single fits ([evaluation-and-design.md, section 5.3](evaluation-and-design.md#53-the-superseded-first-run)). Timing a fit before choosing budgets would have avoided that.
- **Environment surprises found late.** Importing PyTorch before fitting LightGBM or XGBoost in one process aborted on macOS, so each search now runs in its own subprocess. A near-limit upload exceeded the 512 MB container limit, which was found only by running the production image under that limit (`3cc53ee`, [evaluation-and-design.md, section 11](evaluation-and-design.md#11-memory-on-a-512-mb-host)).
- **Live-model behaviour found only by running it.** Trial runs of the agent evaluation on a local instance found a check that rejected a correct clarifying request, a reply that listed only the three invalid rows the tool previewed, and an unplanned retry after the injected failure. Each was fixed before the final run (details in [agent-evaluation.md, section 3](agent-evaluation.md#3-reading-the-results)); the scripted-model tests could not have shown these.
- **A rule changed after seeing results.** The tie-break fix above was correct, but it was made after the CV results were known, and it changed the selection from LightGBM (the code's first bucket rule) to XGBoost, the model the spec's pre-training order also picks. It is disclosed in full; a rule tested on synthetic ties before the real run would have avoided the situation.

## Responsibility

AI tools wrote most of the code and drafts. The author is responsible for the submitted work: its correctness, its security (no API keys or provider credentials in the repository or its history; keys held only in the hosting and CI secret stores; the shared demo access token published deliberately and rotated after grading), the honesty of the reported results, and the academic integrity of the submission. External sources used are the dataset (Ceschin et al., IEEE Security & Privacy, 2018, cited in [README.md](README.md#dataset)) and the documentation of the libraries listed in `pyproject.toml`.
