# CI/CD gate evidence

The workflow `.github/workflows/ci.yml` runs **lint → test → docker → deploy → smoke**. `deploy` runs only for a push to `main` and only when `lint`, `test` and `docker` all succeeded for that commit; Render's auto-deploy is off, so `deploy` is the only way a commit reaches the live service. The four runs below show a normal deploy, two deliberately failing commits that did not deploy, and the revert that did. Job results are captured in [ci-gate-runs.json](ci-gate-runs.json) (`gh run view <id> --json conclusion,headSha,url,jobs,createdAt,displayTitle,event,headBranch`, jobs trimmed to name and conclusion). The repository is public, so the run links open without signing in.

| Run (2026-12-19, UTC) | Commit | lint | test | docker | deploy | smoke | Live `/health` afterwards |
|---|---|---|---|---|---|---|---|
| [50531496004](https://github.com/seantmalone/quantic-goodware/actions/runs/50531496004), 19:44 | `5162e54` agent retry rule | success | success | success | success | success | `5162e54` (first gated deploy of this build) |
| [50532034006](https://github.com/seantmalone/quantic-goodware/actions/runs/50532034006), 19:49 | `3e12d85` deliberate failure (`assert False`) | **failure** | skipped | skipped | skipped | skipped | unchanged |
| [50532092660](https://github.com/seantmalone/quantic-goodware/actions/runs/50532092660), 19:50 | `334469e` deliberately failing test (`pytest.fail`) | success | **failure** | skipped | skipped | skipped | still `5162e54` (checked directly after the run) |
| [50532394352](https://github.com/seantmalone/quantic-goodware/actions/runs/50532394352), 19:53 | `2186e85` deliberate failure removed | success | success | success | success | success | `2186e85` |

How to read it:

- The first deliberate commit (`3e12d85`) added `tests/test_gate_evidence.py` with `assert False`. ruff flags a bare `assert False` (rule B011), so it was stopped one job earlier than intended, in `lint`; everything downstream was skipped. It still shows the gate: no deploy.
- The second (`334469e`) changed the test to `pytest.fail(...)`, which passes lint. The `test` job failed, and `docker`, `deploy` and `smoke` were skipped. The live service kept reporting commit `5162e54` in `/health → git_commit`, so the failing commit never reached it.
- The revert (`2186e85`) passed all five jobs; `deploy` deployed that exact commit and `smoke` confirmed `/health` reported it, the access gate refused an unauthenticated request, and an authenticated prediction worked. This is the build the [agent evaluation](../../agent-evaluation.md) ran against (`build_commit` in `reports/agent_eval.json`).
- Later commits: commits after it change documentation, the environment template (`.env.example`), the evaluation report, evidence files and screenshots, the docs-check and report-rendering scripts (`scripts/check_docs.py`, `scripts/render_agent_eval.py`), one docs test file and a comment in the CI workflow file, but no application code (`git diff 2186e85..HEAD -- src` is empty). So if `/health` reports a later commit, that build serves the same application code that was evaluated.

Screenshots of the run summary pages:

- Test failure blocking the deploy (run 50532092660): [gate-failed-run.png](gate-failed-run.png)
- Successful gated deploy and smoke test (run 50532394352): [gate-success-run.png](gate-success-run.png)
