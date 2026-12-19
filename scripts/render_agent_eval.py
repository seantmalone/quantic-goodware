#!/usr/bin/env python3
"""Render the live agent-evaluation results (reports/agent_eval.json) into agent-evaluation.md.

    .venv/bin/python scripts/render_agent_eval.py           # rewrite the generated block
    .venv/bin/python scripts/render_agent_eval.py --check   # exit 1 if the block is out of date

The block sits between ``BEGIN`` and ``END`` markers (HTML comments) and is replaced whole, so it
can be regenerated after a new run. ``scripts/check_docs.py`` runs the same comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "agent_eval.json"
DOC = ROOT / "agent-evaluation.md"
BEGIN = "<!-- BEGIN generated:agent_eval (scripts/render_agent_eval.py) -->"
END = "<!-- END generated:agent_eval -->"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _args(args: dict) -> str:
    parts = []
    for key, value in args.items():
        parts.append(
            f"{key}={json.dumps(value)}" if not isinstance(value, str) else f"{key}={value}"
        )
    return ", ".join(parts)


def _tools(scenario: dict) -> str:
    turns = scenario["turns"]
    out = []
    for i, turn in enumerate(turns, 1):
        calls = [
            f"step {c['model_step']}: `{c['tool']}`({_cell(_args(c['arguments']))}) {c['status']}"
            for c in turn["tools_called"]
        ]
        text = "; ".join(calls) if calls else "no tool call"
        out.append(f"turn {i}: {text}" if len(turns) > 1 else text)
    return "<br>".join(out)


def counts(data: dict) -> tuple[int, int, int, int]:
    s = data["summary"]
    return s["scenarios_passed"], s["scenarios_total"], s["checks_passed"], s["checks_total"]


def render(data: dict) -> str:
    sp, st, cp, ct = counts(data)
    lines = [
        BEGIN,
        "",
        "| Run | Value |",
        "|---|---|",
        f"| Date (UTC) | {data['run_at_utc']} |",
        f"| Host | `{data['base_url_host']}` |",
        f"| Build commit | `{data['build_commit']}` |",
        f"| Model version | `{data['model_version']}` |",
        f"| AI model | `{data['llm_model']}` |",
        f"| Scenarios passed | {sp}/{st} |",
        f"| Checks passed | {cp}/{ct} |",
        "",
        "| # | Scenario (id) | Expected behaviour | Tools called (model step, arguments, status) "
        "| Turn status | Checks | Latency (s) | Result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, sc in enumerate(data["scenarios"], 1):
        passed = sum(1 for c in sc["checks"] if c["passed"])
        status = ", ".join(t["status"] for t in sc["turns"])
        result = "pass" if sc["passed"] else "**fail**"
        if sc.get("outcome"):
            result += f" (outcome `{sc['outcome']}`)"
        lines.append(
            f"| {n} | {_cell(sc['title'])} (`{sc['id']}`) | {_cell(sc['expected'])} | {_tools(sc)} "
            f"| {status} | {passed}/{len(sc['checks'])} | {sc['latency_s']:.2f} | {result} |"
        )
    failed = [c["name"] for sc in data["scenarios"] for c in sc["checks"] if not c["passed"]]
    lines += [
        "",
        "Failed checks: " + ("; ".join(failed) if failed else "none") + ".",
        "",
        END,
    ]
    return "\n".join(lines)


def current_block(text: str) -> str | None:
    if BEGIN not in text or END not in text:
        return None
    start = text.index(BEGIN)
    return text[start : text.index(END, start) + len(END)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only report whether the block is current")
    args = ap.parse_args(argv)
    block = render(json.loads(REPORT.read_text()))
    text = DOC.read_text()
    old = current_block(text)
    if args.check:
        ok = old == block
        print(
            "agent-evaluation.md block is current" if ok else "agent-evaluation.md block is stale"
        )
        return 0 if ok else 1
    if old is None:
        print(f"markers not found in {DOC.name}", file=sys.stderr)
        return 1
    DOC.write_text(text.replace(old, block))
    print(f"updated {DOC.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
