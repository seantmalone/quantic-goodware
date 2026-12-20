#!/usr/bin/env python3
"""Check the deliverable markdown files against the reports, the model metadata and the code.

    .venv/bin/python scripts/check_docs.py           # errors fail; placeholders are reported
    .venv/bin/python scripts/check_docs.py --final   # placeholders and pending files fail too

Checks:

1. Headline values built from ``reports/*.json``, ``models/production.json`` and code defaults
   (hold-out metrics and confusion matrix, the seven CV rows, top-3/bottom-2 narration, model
   version, split row counts, upload and rate limits, memory-soak peak, the number of live
   agent-evaluation scenarios in ``scripts/agent_eval.py``) appear in the named files.
2. Every number written as ``0.dddd`` (4-6 decimals) equals, at that precision, some value in
   the JSON reports or a difference between two reported means.
3. Relative links resolve to existing files and, for ``#anchors`` into markdown, to a heading;
   backticked repository paths exist (dataset files under ``data/`` are generated, skipped).
4. ``{{LIVE_URL}}`` / ``PENDING:`` markers and not-yet-created files are reported; with
   ``--final`` they are errors, except the markers in ``ALLOWED_PENDING`` (the demo video link,
   added by the author after recording), which must appear exactly once, in README.md.
5. The live agent-evaluation results: the generated block in agent-evaluation.md equals what
   ``scripts/render_agent_eval.py`` renders from ``reports/agent_eval.json``, and the pass
   figures quoted in the text (scenarios and checks, written ``n/N``) match the JSON.
6. A tokenized live link (``?access=<token>``) appears only in README.md and deployed.md, and
   the links there are identical (one distinct link across both files).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    "README.md",
    "evaluation-and-design.md",
    "agent-evaluation.md",
    "deployed.md",
    "ai-tooling.md",
    "docs/demo-script.md",
]
# Files the documents name that are produced later (none left; kept for future use).
PENDING_PATHS: set[str] = set()
# Markers still allowed by --final: the video is recorded and linked by the author last.
ALLOWED_PENDING = {"PENDING:video_link"}
TOKEN_LINK_RE = re.compile(r"\?access=(?!\$|<|…|\.\.\.)[A-Za-z0-9_\-]{16,}")
GENERATED_PREFIXES = ("data/", "reports/cv/", ".venv/", ".cache/")
MARKER_RE = re.compile(r"\{\{LIVE_URL\}\}|PENDING:[\w-]+")
DECIMAL_RE = re.compile(r"(?<![\d.])0\.\d{4,6}(?!\d)")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
CODE_PATH_RE = re.compile(r"`([A-Za-z0-9_.\-/]+/[A-Za-z0-9_.\-/]*)`")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
E_D, README, DEMO, DEPLOYED = DOCS[1], DOCS[0], DOCS[5], DOCS[3]
TOKEN_LINK_DOCS = {README, DEPLOYED}


def _json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def f5(x: float) -> str:
    return f"{x:.5f}"


def pm(mean: float, sd: float) -> str:
    return f"{f5(mean)} ± {f5(sd)}"


def expectations() -> list[tuple[str, str]]:
    """(file, regex) pairs; literal text is escaped."""
    sys.path.insert(0, str(ROOT / "src"))
    from goodware.agent.agent import AgentConfig
    from goodware.data.validation import DEFAULT_MAX_BYTES, DEFAULT_MAX_ROWS
    from goodware.web.settings import WebSettings

    cv, hold, split = (
        _json("reports/cv_results.json"),
        _json("reports/holdout.json"),
        _json("reports/split.json"),
    )
    prod = _json("models/production.json")
    m, c = hold["metrics"], hold["metrics"]["counts"]
    tn, fp, fn, tp = (
        c["true_negative"],
        c["false_positive"],
        c["false_negative"],
        c["true_positive"],
    )
    lit: list[tuple[str, str]] = []
    for doc in (E_D, README, DEMO):
        lit += [(doc, f5(m["auc"])), (doc, f5(m["accuracy"]))]
    lit += [(E_D, f"TN {tn}"), (E_D, f"FP {fp}"), (E_D, f"FN {fn}"), (E_D, f"TP {tp}")]
    lit += [(README, f"TN {tn}, FP {fp}, FN {fn}, TP {tp}")]
    lit += [(DEMO, f"{tn} true negatives, {fp} false positives, {fn} false negatives")]
    lit += [(DEMO, f"{tp} true positives")]
    for doc in (README, E_D, DEPLOYED, DEMO):
        lit.append((doc, prod["model_version"]))
    lit.append((E_D, prod["artifact"]["sha256"]))
    for doc in (README, E_D):
        lit += [(doc, split["dataset"]["csv_sha256"]), (doc, split["dataset"]["commit"])]
    for n in (split["dataset"]["rows"], split["dev"]["rows"], split["holdout"]["rows"]):
        lit += [(E_D, f"{n:,}"), (README, f"{n:,}")]
    lit.append((E_D, f"{split['dataset']['groups']:,}"))
    sel = _json("reports/selection.json")
    lit.append((README, pm(sel["cv"]["auc"]["mean"], sel["cv"]["auc"]["sd"])))
    fsd = cv["first_seen_date_comparison"]
    for key in ("with_first_seen_date", "without_first_seen_date"):
        lit.append((E_D, pm(fsd[key]["auc"]["mean"], fsd[key]["auc"]["sd"])))
    soak = _json("reports/memory_soak.json")
    peak = f"{soak['peak_mib']:.1f} MiB"
    lit += [(E_D, f"overall peak was {peak}"), (README, f"measured peak {peak}")]
    pats = [(doc, re.escape(text)) for doc, text in lit]
    # The number of live agent-evaluation scenarios, written as a word.
    sys.path.insert(0, str(ROOT / "scripts"))
    import agent_eval

    words = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
    ]
    n = words[len(agent_eval.SCENARIOS)]
    # Pass figures from the live run.
    import render_agent_eval

    sp, st, cp, ct = render_agent_eval.counts(_json("reports/agent_eval.json"))
    for doc in ("agent-evaluation.md", README, DEMO, E_D):
        pats.append((doc, re.escape(f"{sp}/{st} scenarios")))
        pats.append((doc, re.escape(f"{cp}/{ct} checks")))
    pats += [
        ("agent-evaluation.md", rf"\b{n} scripted scenarios"),
        (README, rf"\b{n.capitalize()} scenarios run against"),
        (DEMO, rf"\bI ran {n} scenarios"),
    ]
    # The seven CV rows: name, AUC mean ± SD and accuracy mean ± SD on one table line.
    table = cv["table"]
    for r in table:
        auc, acc = pm(r["auc_mean"], r["auc_sd"]), pm(r["accuracy_mean"], r["accuracy_sd"])
        pats.append((E_D, rf"\| {re.escape(r['display'])} \|.*\| {auc} \| {acc} \|"))
    # Narration: top three and bottom two by mean CV AUC.
    ranked = sorted(table, key=lambda r: -r["auc_mean"])
    for r in ranked[:3] + ranked[-2:]:
        text = f"{r['display']}, AUC {f5(r['auc_mean'])} with accuracy {f5(r['accuracy_mean'])}"
        pats.append((DEMO, re.escape(text)))
    # Limits from the code defaults.
    s, a = WebSettings(), AgentConfig()
    mb, rows = DEFAULT_MAX_BYTES // 2**20, f"{DEFAULT_MAX_ROWS:,}"
    for doc in (README, E_D, DEPLOYED):
        pats.append((doc, rf"{mb} MB"))
    for doc in (E_D, DEPLOYED):
        pats.append((doc, re.escape(rows)))
    pats += [
        (DEPLOYED, rf"\| Upload size \| {mb} MB \|"),
        (DEPLOYED, rf"\| Rows per upload \| {rows} \|"),
        (DEPLOYED, rf"{s.rate_chat_per_min} per minute per session, {s.rate_chat_ip_per_min} per"),
        (DEPLOYED, rf"{s.rate_upload_per_min} per minute per session, {s.rate_upload_ip_per_min}"),
        (DEPLOYED, rf"{a.daily_model_call_cap} per UTC day"),
        (DEPLOYED, rf"\| Tool calls per message \| {a.max_tool_calls_per_turn} \|"),
        (README, rf"`AGENT_DAILY_CALL_CAP` \| {a.daily_model_call_cap} \|"),
        (README, rf"`AGENT_MAX_TOOL_CALLS` \| {a.max_tool_calls_per_turn} \|"),
        (README, rf"`UPLOAD_MAX_ROWS` \| {DEFAULT_MAX_ROWS} \|"),
        (E_D, rf"\| Model calls per UTC day, whole app \| {a.daily_model_call_cap},"),
    ]
    return pats


def _floats(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, float):
        return [obj]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _floats(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _floats(v)]
    return []


def allowed_decimals() -> dict[int, set[str]]:
    values = [x for p in sorted((ROOT / "reports").glob("*.json")) for x in _floats(_json(str(p)))]
    values += _floats(_json("models/production.json"))
    cv = _json("reports/cv_results.json")
    means = [r[k] for r in cv["table"] for k in ("auc_mean", "accuracy_mean")]
    for res in cv["feature_set_exploration"]["results"].values():
        means += [v[k]["mean"] for v in res.values() for k in ("auc", "accuracy")]
    values += [abs(x - y) for x, y in itertools.combinations(means, 2)]
    return {d: {f"{v:.{d}f}" for v in values} for d in (4, 5, 6)}


def numeric_errors(doc: str, text: str, allowed: dict[int, set[str]]) -> list[str]:
    out = []
    for match in DECIMAL_RE.finditer(text):
        num = match.group(0)
        if num not in allowed[len(num) - 2]:
            out.append(f"{doc}: {num} is not a value in reports/*.json or models/production.json")
    return out


def slug(heading: str) -> str:
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[`*]", "", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    return {slug(h) for h in HEADING_RE.findall(path.read_text())}


def link_problems(doc: str, text: str) -> tuple[list[str], list[str]]:
    errors, pending = [], []
    base = (ROOT / doc).parent
    for target in LINK_RE.findall(text):
        if re.match(r"^[a-z]+:", target):
            continue
        path_part, _, anchor = target.partition("#")
        path = (base / path_part).resolve() if path_part else ROOT / doc
        if not path.exists():
            errors.append(f"{doc}: link target {target} does not exist")
        elif anchor and path.suffix == ".md" and anchor not in _anchors(path):
            errors.append(f"{doc}: anchor #{anchor} not found in {path.name}")
    for ref in CODE_PATH_RE.findall(text):
        top = ref.split("/")[0]
        if not top or ref.startswith(GENERATED_PREFIXES) or not (ROOT / top).exists():
            continue
        if ref in PENDING_PATHS and not (ROOT / ref).exists():
            pending.append(f"{doc}: {ref} does not exist yet")
        elif not (ROOT / ref).exists():
            errors.append(f"{doc}: referenced path {ref} does not exist")
    return errors, pending


def run(final: bool = False) -> tuple[list[str], list[str]]:
    """Return (errors, pending notes). With ``final``, pending notes are errors too."""
    texts = {doc: (ROOT / doc).read_text() for doc in DOCS}
    errors: list[str] = []
    pending: list[str] = []
    for doc, pattern in expectations():
        if not re.search(pattern, texts[doc]):
            errors.append(f"{doc}: expected text not found: {pattern}")
    allowed = allowed_decimals()
    for doc, text in texts.items():
        errors += numeric_errors(doc, text, allowed)
        link_errors, link_pending = link_problems(doc, text)
        errors += link_errors
        pending += link_pending
        for marker in MARKER_RE.findall(text):
            pending.append(f"{doc}: placeholder {marker}")
    errors += agent_eval_errors(texts)
    errors += token_link_errors(texts)
    allowed_hits = [(doc, m) for doc, text in texts.items() for m in MARKER_RE.findall(text)]
    for marker in ALLOWED_PENDING:
        where = [doc for doc, m in allowed_hits if m == marker]
        if where and where != [README]:
            errors.append(f"{marker} must appear once, in {README}; found in {where}")
    pending = list(dict.fromkeys(pending))
    if final:
        errors += [p for p in pending if not p.endswith(tuple(ALLOWED_PENDING))]
    return errors, pending


def token_link_errors(texts: dict[str, str]) -> list[str]:
    """Tokenized live links appear only in README.md and deployed.md, and are identical."""
    errors = []
    found: dict[str, set[str]] = {}
    for doc, text in texts.items():
        links = {m.group(0) for m in TOKEN_LINK_RE.finditer(text)}
        if not links:
            continue
        if doc not in TOKEN_LINK_DOCS:
            where = f"{README} and {DEPLOYED}"
            errors.append(f"{doc}: contains a tokenized live link; keep it in {where}")
        else:
            found[doc] = links
    for doc in sorted(TOKEN_LINK_DOCS - found.keys()):
        errors.append(f"{doc}: the tokenized live link is missing")
    distinct = set().union(*found.values()) if found else set()
    if len(distinct) > 1:
        errors.append(f"tokenized live links differ between {sorted(found)}; use one link")
    return errors


def agent_eval_errors(texts: dict[str, str]) -> list[str]:
    """The generated results block in agent-evaluation.md matches reports/agent_eval.json."""
    import render_agent_eval

    block = render_agent_eval.render(_json("reports/agent_eval.json"))
    current = render_agent_eval.current_block(texts["agent-evaluation.md"])
    if current is None:
        return ["agent-evaluation.md: generated agent_eval block markers not found"]
    if current != block:
        return ["agent-evaluation.md: results block is stale; run scripts/render_agent_eval.py"]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true", help="fail on placeholders and pending files")
    args = ap.parse_args(argv)
    errors, pending = run(final=args.final)
    for line in pending:
        print(f"PENDING  {line}")
    for line in errors:
        print(f"ERROR    {line}")
    print(f"{len(errors)} error(s), {len(pending)} pending item(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
