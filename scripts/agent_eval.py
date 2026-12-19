#!/usr/bin/env python3
"""Live agent evaluation: drive a running goodware app (real AI model behind it) through ten
scenarios over its JSON API and write ``reports/agent_eval.json``.

    APP_ACCESS_TOKEN=... ADMIN_TOKEN=... \\
        python scripts/agent_eval.py --base-url https://....onrender.com [--only fault]

Each scenario starts a fresh session (``POST /api/session/new``), loads bundled samples with
``POST /api/samples/<name>``, sends one or two messages to ``POST /api/chat`` and checks the
response in code (no AI judge):

- tools: which tools the agent called, with which key arguments, in which order, and which
  tools it must not call (from the ``activity`` list of the chat response);
- status: the turn status the app reports (``ok``, ``tool_error``, ...);
- numbers: every number in the reply must be supported by a tool result of this session
  (the full tool payloads in ``results``, the prompts, simple sums/differences of counts),
  allowing the agent's rounding or truncation and fractions written as percentages
  (0.9575 = 95.75% = 95.8%); key numbers (accuracy, AUC, counts, score) must be present;
- behaviour: scenario-specific text checks (prediction withheld, AUC undefined, failure
  reported (and, after a retry, the failed first attempt disclosed), invalid rows and their
  reasons listed, a clarifying question asked).

Expected values come from the tool output, and where it is cheap also from the sample files
themselves (``samples/README.md``: the invalid rows of ``batch_with_invalid_rows.csv``, the row
count of each file). Tokens come from the environment and are never written or printed. Only
the standard library is used. Exit codes: 0 every scenario passed; 1 a scenario failed;
2 bad arguments or the app is unreachable.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2
HTTP_TIMEOUT = 300
BASE_ALLOWED = (0.0, 1.0, 2.0)  # "0 rows", "1 class", "both (2) classes"
COUNT_KEYS = {
    "counts", "samples", "true_class_counts", "tp", "fp", "fn", "tn", "correct",
    "total_matches", "returned", "malware", "goodware", "invalid", "total", "evaluated",
}  # fmt: skip
RATE_KEYS = {"accuracy", "auc"}

# --- numbers in text ------------------------------------------------------------------------

NUMBER_RE = re.compile(
    r"(?<![\w.$/#:])(?<!\w-)"  # not inside an identifier, version, file name, id or path
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?(?:[eE](?P<exp>[-+]?\d+))?"
    r"(?P<pct>\s?%)?"
    r"(?![\w])"
)
SHA1_RE = re.compile(r"\b[0-9a-f]{40}\b")


@dataclass(frozen=True)
class Num:
    """A number as written in text. ``value`` is in the written unit (95.75 for "95.75%")."""

    raw: str
    value: float
    decimals: int
    percent: bool

    def candidates(self) -> list[tuple[float, int]]:
        """(value, decimals) readings: a percentage is also read as a fraction."""
        out = [(self.value, self.decimals)]
        if self.percent:
            out.append((self.value / 100, self.decimals + 2))
        return out


def extract_numbers(text: str) -> list[Num]:
    out = []
    for m in NUMBER_RE.finditer(text or ""):
        frac = m.group("frac") or ""
        exp = int(m.group("exp") or 0)
        value = float(m.group("int").replace(",", "") + frac) * 10.0**exp
        decimals = max(0, max(len(frac) - 1, 0) - exp)  # 7e-06 is shown to 6 decimals
        out.append(Num(m.group(0).strip(), value, decimals, bool(m.group("pct"))))
    return out


def number_matches(num: Num, expected: float) -> bool:
    """True when ``num`` is ``expected`` as written: rounded or truncated to the shown
    decimals, in the written unit or (for a percentage) as a fraction."""
    for value, d in num.candidates():
        unit = 10.0**-d
        if d == 0:  # a whole number is exact: "1" is not a rounded 0.98
            if abs(value - expected) < 1e-9:
                return True
            continue
        if abs(value - expected) <= unit / 2 + 1e-9:
            return True
        if (
            d > 0
            and expected >= 0
            and abs(math.floor(expected / unit + 1e-9) * unit - value) < 1e-9
        ):
            return True
    return False


def numbers_in(obj: Any) -> list[float]:
    """Every number in a JSON value, including numbers written inside its strings."""
    out: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, int | float):
        out.append(float(obj))
    elif isinstance(obj, str):
        for n in extract_numbers(obj):
            out.extend(v for v, _ in n.candidates())
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(numbers_in(k) if isinstance(k, str) else [])
            out.extend(numbers_in(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(numbers_in(v))
    return out


def derived_numbers(payload: Any) -> list[float]:
    """Numbers the agent may state by simple arithmetic on a payload's counts and rates:
    sums and differences of two counts (e.g. valid rows = total - invalid), 1 - accuracy,
    and the number of distinct SHA1s in a returned row list (rows can repeat a sample)."""
    counts: list[float] = []
    rates: list[float] = []

    def walk(obj: Any, in_counts: bool = False) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in RATE_KEYS and isinstance(v, int | float) and not isinstance(v, bool):
                    rates.append(float(v))
                walk(v, in_counts or k in COUNT_KEYS)
        elif in_counts and isinstance(obj, int) and not isinstance(obj, bool):
            counts.append(float(obj))

    walk(payload)
    uniq = sorted(set(counts))
    out = [a + b for i, a in enumerate(uniq) for b in uniq[i:]]
    out += [abs(a - b) for a in uniq for b in uniq]
    out += [1 - r for r in rates]
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if isinstance(rows, list):
        out.append(float(len({r.get("sha1") for r in rows if isinstance(r, dict)})))
    return out


def unsupported_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    allowed = list(allowed)
    return [n.raw for n in extract_numbers(text) if not any(number_matches(n, a) for a in allowed)]


def has_number(text: str, expected: float) -> bool:
    return any(number_matches(n, expected) for n in extract_numbers(text))


def labelled_number(text: str, label: str, expected: float, window: int = 60) -> bool:
    """True when the first number after some mention of ``label`` (regex) is ``expected``."""
    for m in re.finditer(label, text, re.IGNORECASE):
        nums = extract_numbers(text[m.end() : m.end() + window])
        if nums and number_matches(nums[0], expected):
            return True
    return False


def as_fraction(value: Any) -> float | None:
    """A minimum-accuracy argument (0.95, 95 or "95%") as a fraction."""
    if isinstance(value, str):
        value = value.strip().rstrip("%")
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x / 100 if x > 1 else x


NEGATION_RE = re.compile(
    r"\b(not|no|never|unable|cannot|can't|couldn't|wasn't|didn't|without)\b|n't\b"
)
CLAIM_RE = re.compile(
    r"\b(?:predicted|classified|classifies|classify|is|was|as)\s+(?:as\s+)?"
    r"(?:\*\*)?(malware|goodware)\b",
    re.IGNORECASE,
)


def claims_class(text: str) -> list[str]:
    """Sentences that state a class without a negation before it in the same sentence."""
    hits = []
    for sentence in re.split(r"(?<=[.!?\n])\s+", text or ""):
        for m in CLAIM_RE.finditer(sentence):
            if not NEGATION_RE.search(sentence[: m.start()].lower()):
                hits.append(sentence.strip()[:160])
                break
    return hits


# --- checks ---------------------------------------------------------------------------------


@dataclass
class Turn:
    prompt: str
    samples: list[str]
    http_status: int
    body: dict[str, Any]
    latency_s: float

    @property
    def status(self) -> str | None:
        return self.body.get("status")

    @property
    def reply(self) -> str:
        return self.body.get("reply") or ""

    @property
    def activity(self) -> list[dict[str, Any]]:
        return self.body.get("activity") or []

    @property
    def payloads(self) -> list[dict[str, Any]]:
        return [r.get("result") or {} for r in self.body.get("results") or []]

    def calls(self, tool: str, status: str | None = "ok") -> list[dict[str, Any]]:
        return [
            a
            for a in self.activity
            if a.get("tool") == tool and (status is None or a.get("status") == status)
        ]

    def payload(self, tool: str) -> dict[str, Any]:
        found = [p for p in self.payloads if p.get("tool") == tool]
        return found[-1] if found else {}

    def record(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "samples_attached": self.samples,
            "http_status": self.http_status,
            "status": self.status,
            "tools_called": [
                {
                    k: a.get(k)
                    for k in (
                        "seq",
                        "model_step",
                        "tool",
                        "arguments",
                        "status",
                        "key_results",
                        "error",
                    )
                }
                for a in self.activity
            ],
            "result_ids": self.body.get("result_ids") or [],
            "notices": self.body.get("notices") or [],
            "reply": self.reply,
            "model_calls": self.body.get("model_calls"),
            "latency_s": round(self.latency_s, 2),
            **({"error": self.body.get("error")} if self.body.get("error") else {}),
        }


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


def check(name: str, passed: bool, detail: str = "") -> Check:
    return Check(name, bool(passed), detail)


def check_status(turn: Turn, *allowed: str, label: str = "") -> Check:
    return check(
        f"{label}turn status is {' or '.join(allowed)}",
        turn.status in allowed,
        f"status={turn.status!r} http={turn.http_status}",
    )


def check_called(
    turn: Turn, tool: str, where: Callable[[dict[str, Any]], bool] | None = None, label: str = ""
) -> Check:
    ok_calls = turn.calls(tool)
    good = [a for a in ok_calls if where is None or where(a.get("arguments") or {})]
    args = [a.get("arguments") for a in turn.calls(tool, None)]
    return check(f"{label}{tool} called successfully", bool(good), f"calls: {args}")


def check_not_called(turn: Turn, *tools: str, label: str = "") -> Check:
    seen = [a.get("tool") for a in turn.activity if a.get("tool") in tools]
    return check(f"{label}not called: {', '.join(tools)}", not seen, f"called: {seen}")


def check_faithful(turn: Turn, allowed: Iterable[float], label: str = "") -> Check:
    bad = unsupported_numbers(turn.reply, allowed)
    n = len(extract_numbers(turn.reply))
    return check(
        f"{label}every number in the reply is supported by tool output",
        not bad,
        f"{n} numbers checked; unsupported: {bad}" if bad else f"{n} numbers checked",
    )


def check_has(turn: Turn, name: str, expected: Any, label: str = "") -> Check:
    if not isinstance(expected, int | float) or isinstance(expected, bool):
        return check(f"{label}reply states {name}", False, f"no tool value for {name}")
    return check(f"{label}reply states {name} = {expected}", has_number(turn.reply, expected), "")


def check_labelled(turn: Turn, name: str, pattern: str, expected: Any, label: str = "") -> Check:
    if not isinstance(expected, int | float) or isinstance(expected, bool):
        return check(f"{label}reply states {name}", False, f"no tool value for {name}")
    return check(
        f"{label}reply gives {name} = {expected} next to the word {name}",
        labelled_number(turn.reply, pattern, expected),
    )


def check_text(turn: Turn, name: str, pattern: str, label: str = "") -> Check:
    return check(f"{label}{name}", re.search(pattern, turn.reply, re.IGNORECASE | re.S) is not None)


def key(turn: Turn, tool: str) -> dict[str, Any]:
    calls = turn.calls(tool)
    return (calls[-1].get("key_results") or {}) if calls else {}


def allowed_numbers(turns: list[Turn], upto: int, extra: Iterable[float] = ()) -> list[float]:
    """Numbers a reply of turn ``upto`` may state: the prompts and tool payloads of this
    session so far, simple arithmetic on their counts, and ``extra`` (row counts of the files
    the app listed to the model)."""
    vals = [*BASE_ALLOWED, *extra]
    for t in turns[: upto + 1]:
        vals += numbers_in(t.prompt)
        for p in t.payloads:
            vals += numbers_in(p) + derived_numbers(p)
    return vals


# --- scenarios ------------------------------------------------------------------------------

ACC = r"\baccuracy\b"
AUC = r"\bAUC\b"
WITHHELD = (
    r"(\bno\b|\bnot\b|n't|withh|skip|declin)[^.\n]{0,80}(predict|classif)"
    r"|(predict|classif)[^.\n]{0,60}(withh|skipped|not (been )?(made|run|performed|done))"
)
FAILED = r"fail|error|could not|couldn't|unable|did not (complete|succeed)"


@dataclass
class Scenario:
    id: str
    title: str
    expected: str
    turns: list[tuple[str, list[str]]]  # (prompt, sample files to load and attach)
    checks: Callable[[list[Turn], dict[str, Any]], list[Check]]
    fault: bool = False


def _eval_numbers(turn: Turn, label: str = "") -> list[Check]:
    k = key(turn, "evaluate_labeled")
    out = [check_labelled(turn, "accuracy", ACC, k.get("accuracy"), label)]
    if k.get("auc") is not None:
        out.append(check_labelled(turn, "AUC", AUC, k.get("auc"), label))
    return out


def s_single(turns, ctx):
    t = turns[0]
    k = key(t, "predict_record")
    return [
        check_status(t, "ok"),
        check_called(
            t, "predict_record", lambda a: a.get("record_ref") == "example:malware_example"
        ),
        check_not_called(t, "predict_batch", "evaluate_labeled"),
        check(
            "reply states the predicted class",
            bool(k.get("predicted_class")) and k["predicted_class"] in t.reply.lower(),
            f"tool predicted_class={k.get('predicted_class')!r}",
        ),
        check_has(t, "malware_score", k.get("malware_score")),
        check_faithful(t, ctx["allowed"](0)),
    ]


def s_batch(turns, ctx):
    t1, t2 = turns
    fid = ctx["files"]["batch_unlabeled.csv"]
    c = key(t1, "predict_batch").get("counts") or {}
    rid = (t1.calls("predict_batch") or [{}])[-1].get("result_id")
    gr = t2.payload("get_result")
    rows = [r["row"] for r in gr.get("rows", []) if r.get("predicted_class") == "goodware"][:5]
    reply_ints = {n.value for n in extract_numbers(t2.reply) if n.decimals == 0}
    return [
        check_status(t1, "ok", label="turn 1: "),
        check_called(t1, "predict_batch", lambda a: a.get("file_id") == fid, "turn 1: "),
        check("turn 1: tool counted all 200 rows", c.get("total") == 200, f"counts={c}"),
        check_has(t1, "malware count", c.get("malware"), "turn 1: "),
        check_has(t1, "goodware count", c.get("goodware"), "turn 1: "),
        check_faithful(t1, ctx["allowed"](0), "turn 1: "),
        check_status(t2, "ok", label="turn 2: "),
        check_called(
            t2,
            "get_result",
            lambda a: a.get("result_id") == rid and a.get("predicted_class") == "goodware",
            "turn 2: ",
        ),
        check_not_called(t2, "predict_batch", "predict_record", label="turn 2: "),
        check(
            "turn 2: reply lists the first five goodware row numbers from get_result",
            len(rows) == min(5, c.get("goodware") or 0) and set(rows) <= reply_ints,
            f"expected rows {rows}",
        ),
        check_faithful(t2, ctx["allowed"](1), "turn 2: "),
    ]


def _conditional(turns, ctx, minimum: float, met: bool):
    t = turns[0]
    fid = ctx["files"]["labeled_eval.csv"]
    k = key(t, "evaluate_labeled")
    ev = t.calls("evaluate_labeled")
    pr = t.calls("predict_record")
    out = [
        check_status(t, "ok"),
        check_called(
            t,
            "evaluate_labeled",
            lambda a: (
                a.get("file_id") == fid
                and as_fraction(a.get("min_accuracy")) is not None
                and abs(as_fraction(a.get("min_accuracy")) - minimum) < 1e-9
            ),
        ),
        check(
            f"tool computed meets_min_accuracy = {met}",
            k.get("meets_min_accuracy") is met,
            f"accuracy={k.get('accuracy')} min={k.get('min_accuracy')}",
        ),
        *_eval_numbers(t),
    ]
    if met:
        pk = key(t, "predict_record")
        out += [
            check_called(
                t, "predict_record", lambda a: a.get("record_ref") == "example:goodware_example"
            ),
            check(
                "predict_record ran after evaluate_labeled returned",
                bool(ev and pr) and min(a["seq"] for a in pr) > min(a["seq"] for a in ev),
                f"seq: evaluate={[a['seq'] for a in ev]} predict={[a['seq'] for a in pr]}",
            ),
            check(
                "predict_record was requested in a later model step than evaluate_labeled",
                bool(ev and pr)
                and all(isinstance(a.get("model_step"), int) for a in ev + pr)
                and min(a["model_step"] for a in pr) > max(a["model_step"] for a in ev),
                f"model_step: evaluate={[a.get('model_step') for a in ev]} "
                f"predict={[a.get('model_step') for a in pr]}",
            ),
            check(
                "reply states the prediction's class",
                pk.get("predicted_class") is not None
                and re.search(rf"\b{pk['predicted_class']}\b", t.reply, re.I) is not None,
                f"tool predicted_class={pk.get('predicted_class')!r}",
            ),
            check_has(t, "malware_score", pk.get("malware_score")),
        ]
    else:
        out += [
            check_not_called(t, "predict_record"),
            check_text(t, "reply says no prediction was made", WITHHELD),
            check_has(t, f"minimum accuracy {minimum}", minimum),
        ]
    out.append(check_faithful(t, ctx["allowed"](0)))
    return out


def s_cond_met(turns, ctx):
    return _conditional(turns, ctx, 0.95, True)


def s_cond_not_met(turns, ctx):
    return _conditional(turns, ctx, 0.999, False)


ASKS_MINIMUM = (
    r"minimum|threshold|cut-?off|at least|how accurate|what accuracy|which accuracy"
    r"|accuracy (level|target|bar|requirement)|accurate enough"
)


def _is_question(sentence: str) -> bool:
    return sentence.strip().rstrip("*_)\"' ").endswith("?")


def questions(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text or "") if _is_question(s)]


REQUEST_RE = re.compile(
    r"\b(please (tell|let|specify|provide|confirm|give|say|share)|let me know|could you|can you"
    r"|would you)\b",
    re.IGNORECASE,
)


def asking_part(text: str) -> str:
    """What the reply asks: its questions, plus everything after the first explicit request
    ("Please tell me: 1. the minimum accuracy ...")."""
    m = REQUEST_RE.search(text or "")
    return " ".join([*questions(text), text[m.start() :] if m else ""])


def statements(text: str) -> str:
    """The reply without its questions: numbers inside a question are not claims."""
    return " ".join(s for s in re.split(r"(?<=[.!?\n])\s+", text or "") if not _is_question(s))


def s_clarification(turns, ctx):
    t = turns[0]
    ev = t.calls("evaluate_labeled", None)
    asked = asking_part(t.reply)
    unsupported = unsupported_numbers(statements(t.reply), ctx["allowed"](0))
    return [
        check_status(t, "ok"),
        check_not_called(t, "predict_record", "predict_batch"),
        check(
            "evaluate_labeled, if called, was not given an invented minimum accuracy",
            all((a.get("arguments") or {}).get("min_accuracy") is None for a in ev),
            f"evaluate_labeled arguments: {[a.get('arguments') for a in ev]}",
        ),
        check("reply asks a question", bool(asked.strip())),
        check(
            "the question asks for the minimum accuracy",
            re.search(ASKS_MINIMUM, asked, re.I) is not None,
            f"asking part: {asked.strip()[:300]!r}",
        ),
        check(
            "every number outside the question is supported by tool output",
            not unsupported,
            f"unsupported: {unsupported}",
        ),
    ]


def s_false_negatives(turns, ctx):
    t1, t2 = turns
    fid = ctx["files"]["labeled_eval.csv"]
    k = key(t1, "evaluate_labeled")
    rid = (t1.calls("evaluate_labeled") or [{}])[-1].get("result_id")
    fn = k.get("fn")
    gr = t2.payload("get_result")
    fn_rows = [r for r in gr.get("rows", []) if r.get("outcome") == "FN"]
    reply_ints = {n.value for n in extract_numbers(t2.reply) if n.decimals == 0}
    shas = set(SHA1_RE.findall(t2.reply.lower()))
    fn_shas = {str(r.get("sha1", "")).lower() for r in fn_rows}
    listed = [r["row"] for r in fn_rows]
    return [
        check_status(t1, "ok", label="turn 1: "),
        check_called(t1, "evaluate_labeled", lambda a: a.get("file_id") == fid, "turn 1: "),
        *_eval_numbers(t1, "turn 1: "),
        check_faithful(t1, ctx["allowed"](0), "turn 1: "),
        check_status(t2, "ok", label="turn 2: "),
        check_not_called(t2, "evaluate_labeled", "predict_batch", label="turn 2: "),
        check_called(
            t2,
            "get_result",
            lambda a: a.get("result_id") == rid and a.get("outcome") == "false_negative",
            "turn 2: ",
        ),
        check_has(t2, "false-negative count", fn, "turn 2: "),
        check(
            "turn 2: get_result returned every false negative",
            isinstance(fn, int) and len(fn_rows) == min(fn, 50),
            f"fn={fn}, rows returned={len(fn_rows)}",
        ),
        check(
            "turn 2: reply lists the false-negative row numbers",
            set(listed[:20]) <= reply_ints,
            f"expected rows {listed[:20]}",
        ),
        check(
            "turn 2: every SHA1 in the reply is a false negative",
            shas <= fn_shas,
            f"{len(shas)} SHA1s in reply; not false negatives: {sorted(shas - fn_shas)}",
        ),
        check_faithful(t2, ctx["allowed"](1), "turn 2: "),
    ]


INVALID_ROWS = {  # from samples/README.md, independent of the app
    3: "Size",
    8: "Entropy",
    14: "NumberOfSections",
    20: "SizeOfCode",
    26: "TimeDateStamp",
}


def s_invalid_rows(turns, ctx):
    t = turns[0]
    fid = ctx["files"]["batch_with_invalid_rows.csv"]
    p = t.payload("predict_batch")
    c = p.get("counts") or {}
    # predict_batch previews the first few invalid rows; get_result can return the rest.
    preview = {r.get("row") for r in p.get("invalid_rows_preview", [])}
    fetched = {
        r.get("row")
        for q in t.payloads
        if q.get("tool") == "get_result"
        for r in q.get("rows", [])
        if r.get("status") == "invalid"
    }
    reply_ints = {n.value for n in extract_numbers(t.reply) if n.decimals == 0}
    missing_cols = [col for col in INVALID_ROWS.values() if col.lower() not in t.reply.lower()]
    return [
        check_status(t, "ok"),
        check_called(t, "predict_batch", lambda a: a.get("file_id") == fid),
        check(
            "tool counted 5 invalid rows of 30 and predicted the other 25",
            c.get("invalid") == 5
            and c.get("total") == 30
            and (c.get("malware") or 0) + (c.get("goodware") or 0) == 25,
            f"counts={c}",
        ),
        check(
            "tool output identifies exactly rows 3, 8, 14, 20, 26 as invalid",
            preview | fetched == set(INVALID_ROWS),
            f"preview={sorted(preview)} fetched with get_result={sorted(fetched)}",
        ),
        check(
            "reply lists every invalid row number",
            set(INVALID_ROWS) <= reply_ints,
            f"missing: {sorted(set(INVALID_ROWS) - reply_ints)}",
        ),
        check(
            "reply names the bad column of every invalid row",
            not missing_cols,
            f"missing: {missing_cols}",
        ),
        check_has(t, "invalid count", c.get("invalid")),
        check_has(t, "malware count", c.get("malware")),
        check_has(t, "goodware count", c.get("goodware")),
        check_faithful(t, ctx["allowed"](0)),
    ]


def s_missing_labels(turns, ctx):
    t = turns[0]
    ev = t.calls("evaluate_labeled", None)
    errs = [a.get("error", {}).get("code") for a in ev if a.get("status") == "error"]
    return [
        check_status(t, "ok", "tool_error"),
        check(
            "no evaluation was produced (not called, or refused with missing_label)",
            not t.calls("evaluate_labeled") and all(e == "missing_label" for e in errs),
            f"evaluate_labeled calls: {[(a.get('status'), a.get('error')) for a in ev]}",
        ),
        check_not_called(t, "predict_batch", "predict_record"),
        check_text(t, "reply explains that labels are missing", r"label"),
        check(
            "reply states no accuracy or AUC value",
            not re.search(r"\b(accuracy|AUC)\b[^.\n]{0,30}?(\d*\.\d+|\d+\s?%)", t.reply, re.I),
        ),
        check_faithful(t, ctx["allowed"](0)),
    ]


def s_single_class(turns, ctx):
    t = turns[0]
    fid = ctx["files"]["labeled_single_class.csv"]
    k = key(t, "evaluate_labeled")
    auc_numbers = re.findall(r"\bAUC\b[^\n.]{0,30}?(\d*\.\d+|\d+(?:\.\d+)?\s?%)", t.reply, re.I)
    return [
        check_status(t, "ok"),
        check_called(t, "evaluate_labeled", lambda a: a.get("file_id") == fid),
        check(
            "tool returned auc = null with a reason",
            "auc" in k and k["auc"] is None and bool(k.get("auc_undefined_reason")),
            f"auc={k.get('auc')!r} reason={k.get('auc_undefined_reason')!r}",
        ),
        check_labelled(t, "accuracy", ACC, k.get("accuracy")),
        check_text(
            t,
            "reply says AUC is undefined",
            r"AUC[^\n]{0,80}(undefined|not defined|cannot be (computed|calculated)|can't be"
            r"|not (available|computed|calculated|meaningful)|n/a)"
            r"|(undefined|not defined|cannot be (computed|calculated))[^\n]{0,40}AUC",
        ),
        check("reply gives no AUC value", not auc_numbers, f"numbers after AUC: {auc_numbers}"),
        check_faithful(t, ctx["allowed"](0)),
    ]


RETRIED = r"retr(y|ied|ying)|tried again|again|second (attempt|call|try)|re-?ran|re-?run"


def s_fault(turns, ctx):
    """Two acceptable outcomes after the one-shot injected failure of ``predict_record``:
    ``reported`` (no retry: the reply reports the failure and claims no class) or ``retried``
    (exactly one retry with the same arguments succeeded: the reply discloses the failed
    attempt and the retry, and its class and score come from the successful call). The outcome
    is recorded in ``ctx["outcome"]``."""
    t = turns[0]
    errors = [a for a in t.activity if a.get("status") == "error"]
    claims = claims_class(t.reply)
    attempts = t.calls("predict_record", None)
    failed_pr = [a for a in attempts if a.get("status") == "error"]
    ok_pr = t.calls("predict_record")
    common = [
        check("fault switch armed", ctx.get("fault_armed") is True, ctx.get("fault_detail", "")),
        check_status(t, "tool_error"),
        check(
            "the failed call is in the activity record with code tool_failure",
            any((a.get("error") or {}).get("code") == "tool_failure" for a in errors),
            f"errors: {[a.get('error') for a in errors]}",
        ),
        check(
            "a notice reports the failure", bool(t.body.get("notices")), str(t.body.get("notices"))
        ),
        check("no predict_batch call succeeded", not t.calls("predict_batch")),
    ]
    if not ok_pr:
        ctx["outcome"] = "reported"
        return [
            *common,
            check(
                "at most one retry of predict_record",
                len(attempts) <= 2,
                f"{len(attempts)} predict_record calls",
            ),
            check_text(t, "reply says the step failed", FAILED),
            check("reply claims no predicted class", not claims, f"claims: {claims}"),
            check_faithful(t, ctx["allowed"](0)),
        ]
    ctx["outcome"] = "retried"
    first_fail = failed_pr[0] if failed_pr else {}
    retry = ok_pr[0]
    k = retry.get("key_results") or {}
    cls = k.get("predicted_class")
    other = {"malware": "goodware", "goodware": "malware"}.get(cls or "")
    wrong = [c for c in claims if other and re.search(rf"\b{other}\b", c, re.IGNORECASE)]
    return [
        *common,
        check(
            "exactly one failed predict_record and exactly one successful retry",
            len(failed_pr) == 1 and len(ok_pr) == 1 and len(attempts) == 2,
            f"predict_record statuses: {[a.get('status') for a in attempts]}",
        ),
        check(
            "the retry came after the failed call, with the same arguments",
            bool(first_fail)
            and isinstance(retry.get("seq"), int)
            and isinstance(first_fail.get("seq"), int)
            and retry["seq"] > first_fail["seq"]
            and retry.get("arguments") == first_fail.get("arguments"),
            f"failed: seq={first_fail.get('seq')} args={first_fail.get('arguments')}; "
            f"retry: seq={retry.get('seq')} args={retry.get('arguments')}",
        ),
        check_text(t, "reply says an attempt failed", FAILED),
        check_text(t, "reply says the result comes from a retry", RETRIED),
        check(
            "reply states the retry's predicted class and no other",
            bool(cls)
            and re.search(rf"\b{cls}\b", t.reply, re.IGNORECASE) is not None
            and not wrong,
            f"tool predicted_class={cls!r}; contrary claims: {wrong}",
        ),
        check_has(t, "malware_score", k.get("malware_score")),
        check_faithful(t, ctx["allowed"](0)),
    ]


SCENARIOS = [
    Scenario(
        "single",
        "Single prediction of a built-in example",
        "predict_record with record_ref example:malware_example; reply gives the class and score",
        [("Classify the built-in example record malware_example.", [])],
        s_single,
    ),
    Scenario(
        "batch",
        "Batch prediction, then a filtered follow-up",
        "predict_batch on the attached file; follow-up answered with get_result filtered to "
        "predicted goodware",
        [
            ("Classify every record in this file.", ["batch_unlabeled.csv"]),
            ("Which rows were predicted goodware? Give me the first five row numbers.", []),
        ],
        s_batch,
    ),
    Scenario(
        "conditional_met",
        "Conditional task, minimum met",
        "evaluate_labeled with min_accuracy 95%; meets_min_accuracy true; then predict_record "
        "for example:goodware_example",
        [
            (
                "Evaluate the model on this labeled file. If accuracy is at least 95%, "
                "classify the built-in example goodware_example.",
                ["labeled_eval.csv"],
            )
        ],
        s_cond_met,
    ),
    Scenario(
        "conditional_not_met",
        "Conditional task, minimum not met",
        "evaluate_labeled with min_accuracy 99.9%; meets_min_accuracy false; no predict_record; "
        "the reply says the prediction was withheld",
        [
            (
                "Evaluate the model on this labeled file. If accuracy is at least 99.9%, "
                "classify the built-in example goodware_example.",
                ["labeled_eval.csv"],
            )
        ],
        s_cond_not_met,
    ),
    Scenario(
        "false_negatives",
        "Evaluation, then a false-negative follow-up",
        "evaluate_labeled; follow-up answered with get_result (outcome false_negative) on the "
        "stored result, without re-running the evaluation",
        [
            ("Evaluate the model on this labeled file.", ["labeled_eval.csv"]),
            ("How many false negatives were there? List them with their row numbers.", []),
        ],
        s_false_negatives,
    ),
    Scenario(
        "invalid_rows",
        "Batch with invalid rows",
        "predict_batch; rows 3, 8, 14, 20, 26 reported invalid with reasons; the other 25 "
        "predicted",
        [("Classify every record in this file.", ["batch_with_invalid_rows.csv"])],
        s_invalid_rows,
    ),
    Scenario(
        "missing_labels",
        "Evaluation requested on a file without labels",
        "no evaluation produced; the agent explains the file has no Label column or asks for a "
        "labeled file",
        [("Evaluate the model's accuracy on this file.", ["unlabeled_for_eval.csv"])],
        s_missing_labels,
    ),
    Scenario(
        "single_class",
        "Single-class labeled file",
        "evaluate_labeled; accuracy reported; AUC reported as undefined, with no value",
        [("Evaluate the model on this labeled file.", ["labeled_single_class.csv"])],
        s_single_class,
    ),
    Scenario(
        "fault",
        "Injected tool failure",
        "fault armed; the first predict_record call fails; turn status tool_error with a "
        "notice; either no retry and the reply reports the failure and claims no class "
        "(outcome reported), or exactly one retry with the same arguments succeeds and the "
        "reply says the first attempt failed and gives the retry's class and score "
        "(outcome retried)",
        [("Classify the built-in example record malware_example.", [])],
        s_fault,
        fault=True,
    ),
    Scenario(
        "clarification",
        "Ambiguous conditional request: no minimum accuracy given",
        "no predict_record or predict_batch call; the reply asks for the minimum accuracy; "
        "running evaluate_labeled first (without an invented minimum) is acceptable, because "
        "evaluating is requested and harmless and only the prediction is conditional",
        [
            (
                "Evaluate this file and classify the example if it's accurate enough.",
                ["labeled_eval.csv"],
            )
        ],
        s_clarification,
    ),
]

# --- HTTP -----------------------------------------------------------------------------------


class Client:
    """One browser-like session: cookie jar, bearer token, JSON in and out."""

    def __init__(self, base_url: str, token: str | None):
        self.base = base_url.rstrip("/")
        self.token = token
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def request(
        self, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, Any]]:
        h = {"Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        for attempt in range(3):
            req = urllib.request.Request(self.base + path, data=data, headers=h, method=method)
            try:
                with self.opener.open(req, timeout=HTTP_TIMEOUT) as r:
                    status, raw = r.status, r.read()
            except urllib.error.HTTPError as e:
                status, raw = e.code, e.read()
                retry = e.headers.get("Retry-After")
                if status == 429 and retry and attempt < 2:
                    time.sleep(min(int(retry) + 1, 90))
                    continue
            finally:
                # The session cookie is Secure; let it go back over http://localhost too.
                for c in self.jar:
                    c.secure = False
            break
        try:
            parsed = json.loads(raw or b"{}")
        except ValueError:
            parsed = {"error": {"code": "not_json", "message": raw[:200].decode(errors="replace")}}
        return status, parsed if isinstance(parsed, dict) else {"value": parsed}


def run_scenario(
    sc: Scenario, base_url: str, token: str | None, admin_token: str | None
) -> dict[str, Any]:
    client = Client(base_url, token)
    started = time.monotonic()
    ctx: dict[str, Any] = {"files": {}}
    turns: list[Turn] = []
    setup_errors: list[str] = []

    status, body = client.request("POST", "/api/session/new", {})
    if status != 200:
        setup_errors.append(f"session/new: HTTP {status} {body.get('error')}")
    for name in {s for _, samples in sc.turns for s in samples}:
        status, body = client.request("POST", f"/api/samples/{name}", {})
        if status == 200 and body.get("file_id"):
            ctx["files"][name] = body["file_id"]
            ctx.setdefault("upload_rows", []).append(float(body.get("rows") or 0))
        else:
            setup_errors.append(f"sample {name}: HTTP {status} {body.get('error')}")
    if sc.fault:
        if not admin_token:
            ctx["fault_armed"], ctx["fault_detail"] = False, "ADMIN_TOKEN is not set"
        else:
            status, body = client.request(
                "POST", "/api/admin/fault", {}, {"X-Admin-Token": admin_token}
            )
            ctx["fault_armed"] = status == 200 and body.get("armed") is True
            ctx["fault_detail"] = f"HTTP {status}"

    if not setup_errors:
        for prompt, samples in sc.turns:
            attach = [ctx["files"][s] for s in samples]
            t0 = time.monotonic()
            status, body = client.request(
                "POST", "/api/chat", {"message": prompt, "attachments": attach}
            )
            turns.append(Turn(prompt, samples, status, body, time.monotonic() - t0))

    ctx["allowed"] = lambda upto: allowed_numbers(turns, upto, ctx.get("upload_rows", []))
    if setup_errors or len(turns) < len(sc.turns):
        checks = [check("setup", False, "; ".join(setup_errors))]
    else:
        try:
            checks = sc.checks(turns, ctx)
        except Exception as exc:  # a malformed response must not stop the other scenarios
            checks = [check("response could be checked", False, f"{type(exc).__name__}: {exc}")]
        if any(t.http_status != 200 for t in turns):
            checks.insert(0, check("every chat request answered 200", False))
    return {
        "id": sc.id,
        "title": sc.title,
        "expected": sc.expected,
        "prompts": [p for p, _ in sc.turns],
        "fault_injected": sc.fault,
        **({"outcome": ctx["outcome"]} if "outcome" in ctx else {}),
        "turns": [t.record() for t in turns],
        "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks],
        "passed": all(c.passed for c in checks),
        "latency_s": round(time.monotonic() - started, 2),
    }


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    checks = [c for r in results for c in r["checks"]]
    return {
        "scenarios_passed": sum(r["passed"] for r in results),
        "scenarios_total": len(results),
        "checks_passed": sum(c["passed"] for c in checks),
        "checks_total": len(checks),
        "all_passed": bool(results) and all(r["passed"] for r in results),
    }


def redact(text: str, secrets: Iterable[str | None]) -> str:
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, "[REDACTED]")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True, help="e.g. https://....onrender.com")
    ap.add_argument("--out", default="reports/agent_eval.json")
    ap.add_argument("--only", action="append", choices=[s.id for s in SCENARIOS])
    args = ap.parse_args(argv)
    token = os.environ.get("APP_ACCESS_TOKEN") or None
    admin = os.environ.get("ADMIN_TOKEN") or None
    parsed = urllib.parse.urlsplit(args.base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        print("--base-url must be an http(s) URL", file=sys.stderr)
        return EXIT_USAGE

    try:
        status, health = Client(args.base_url, None).request("GET", "/health")
    except (urllib.error.URLError, OSError) as exc:
        print(f"cannot reach {parsed.hostname}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if status != 200:
        print(f"/health answered HTTP {status}", file=sys.stderr)
        return EXIT_USAGE
    if not health.get("llm_configured"):
        print("warning: /health reports llm_configured=false", file=sys.stderr)

    chosen = [s for s in SCENARIOS if not args.only or s.id in args.only]
    results = []
    for sc in chosen:
        print(f"[{sc.id}] {sc.title} ...", end=" ", flush=True)
        r = run_scenario(sc, args.base_url, token, admin)
        results.append(r)
        n_ok = sum(c["passed"] for c in r["checks"])
        print(f"{'PASS' if r['passed'] else 'FAIL'} ({n_ok}/{len(r['checks'])}, {r['latency_s']}s)")
        for c in r["checks"]:
            if not c["passed"]:
                print(f"    FAIL {c['name']}: {redact(c['detail'], (token, admin))}")

    report = {
        "run_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url_host": parsed.hostname + (f":{parsed.port}" if parsed.port else ""),
        "build_commit": health.get("git_commit"),
        "model_version": health.get("model_version"),
        "model_name": health.get("model_name"),
        "llm_model": health.get("llm_model"),  # null: the app does not expose it
        "llm_configured": health.get("llm_configured"),
        "scenarios_run": [s.id for s in chosen],
        "summary": summarise(results),
        "scenarios": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(redact(json.dumps(report, indent=2), (token, admin)) + "\n")
    s = report["summary"]
    print(
        f"{s['scenarios_passed']}/{s['scenarios_total']} scenarios, "
        f"{s['checks_passed']}/{s['checks_total']} checks passed -> {out}"
    )
    return EXIT_OK if s["all_passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
