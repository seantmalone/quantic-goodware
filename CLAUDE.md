# Claude Code instructions for this folder

## Delegation

- The main session (Fable) does orchestration, evaluation, and decision-making: planning, choosing between options, reviewing subagent output, and judging results. Do not delegate those.
- Implementation goes to Opus subagents: pass `model: "opus"` on the Agent tool call or Workflow `agent()` call. One self-contained task per dispatch.
- Routine work goes to a lower model (`sonnet` or `haiku`): running builds, tests, training and evaluation jobs, deploys, log and file lookups, screenshots, and mechanical edits.
- Do not message a subagent while it is working; wait for its report.

## Submission prep (do only when Sean says so)

- Inviting `quantic-grader` as a repo collaborator is a submission-prep task. Do not invite until Sean explicitly asks.

## Deployed access

- The live URL is protected by a shared access token carried in the link (same approach as `quantic-mosaic`).
