"""scripts/agent_eval.py: number extraction and the scenario checks, on canned chat
responses (no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import agent_eval as ae  # noqa: E402

# --- number extraction and matching ----------------------------------------------------------


def test_extract_numbers_reads_percent_commas_and_decimals():
    nums = ae.extract_numbers("Accuracy 95.75% on 1,583 rows; AUC 0.9912, FN 3.")
    assert [(n.value, n.decimals, n.percent) for n in nums] == [
        (95.75, 2, True),
        (1583.0, 0, False),
        (0.9912, 4, False),
        (3.0, 0, False),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "result r_1a2b3c",
        "file labeled_eval.csv",
        "SHA1 199afbb863edcd8a062bf1dd2912e4cef53295cf",
        "ref file:abc#1",
        "3rd row",
        "path /results/12",
    ],
)
def test_extract_numbers_skips_identifiers(text):
    assert ae.extract_numbers(text) == []


def test_scientific_notation_is_read_with_its_precision():
    (num,) = ae.extract_numbers("score 7e-06")
    assert (num.value, num.decimals) == (pytest.approx(7e-06), 6)
    assert ae.number_matches(num, 0.000007) and not ae.number_matches(num, 0.000009)


def test_markdown_and_sentence_end_numbers_are_read():
    assert [n.value for n in ae.extract_numbers("**0.982**. Rows: 3, 8.")] == [0.982, 3.0, 8.0]


@pytest.mark.parametrize(
    ("written", "expected", "ok"),
    [
        ("0.9575", 0.9575, True),
        ("95.75%", 0.9575, True),
        ("95.8%", 0.9575, True),  # rounded
        ("95.7%", 0.9575, True),  # truncated
        ("96%", 0.9575, True),
        ("95.6%", 0.9575, False),
        ("0.98", 0.982, True),
        ("0.99", 0.982, False),
        ("98.2%", 0.982, True),
        ("12", 12, True),
        ("13", 12, False),
        ("1", 0.98, False),  # an integer is never a rounded score
        ("1.000", 0.99996, True),
        ("99.9%", 0.999, True),
        ("99.9%", 99.9, True),
    ],
)
def test_number_matches(written, expected, ok):
    (num,) = ae.extract_numbers(written)
    assert ae.number_matches(num, expected) is ok


def test_numbers_in_reads_nested_values_and_strings_but_not_bools():
    payload = {"a": 1, "b": [2.5, {"c": "row 26: TimeDateStamp = 12.5"}], "ok": True}
    assert sorted(ae.numbers_in(payload)) == [1.0, 2.5, 12.5, 26.0]


def test_derived_numbers_cover_valid_rows_and_error_rate():
    payload = {"counts": {"malware": 14, "goodware": 11, "invalid": 5, "total": 30}}
    derived = ae.derived_numbers(payload)
    assert 25 in derived  # malware + goodware, total - invalid
    rate = ae.derived_numbers({"accuracy": 0.96})
    assert any(abs(x - 0.04) < 1e-9 for x in rate)
    assert ae.derived_numbers({"first_rows": [{"row": 4}, {"row": 9}]}) == []
    rows = [{"row": 41, "sha1": "a"}, {"row": 291, "sha1": "a"}, {"row": 7, "sha1": "b"}]
    assert 2 in ae.derived_numbers({"rows": rows})  # distinct samples among returned rows


def test_unsupported_numbers_flags_invented_values():
    allowed = [0.9575, 500, 9, 12]
    assert ae.unsupported_numbers("Accuracy 95.75% on 500 rows, FN 9, FP 12.", allowed) == []
    assert ae.unsupported_numbers("Accuracy 97% and AUC 0.99.", allowed) == ["97%", "0.99"]


def test_labelled_number():
    text = "The minimum accuracy of 99.9% was not met: accuracy was 95.75%."
    assert ae.labelled_number(text, ae.ACC, 0.9575)
    assert not ae.labelled_number("Accuracy: 97.1%", ae.ACC, 0.9575)
    assert not ae.labelled_number("No numbers here about accuracy.", ae.ACC, 0.9575)


@pytest.mark.parametrize(("value", "frac"), [(0.95, 0.95), (95, 0.95), ("95%", 0.95), ("x", None)])
def test_as_fraction(value, frac):
    assert ae.as_fraction(value) == frac


def test_claims_class_ignores_negated_sentences():
    assert ae.claims_class("The record was classified as malware.") != []
    assert ae.claims_class("It is **goodware** with score 0.01.") != []
    assert ae.claims_class("The record could not be classified as malware or goodware.") == []
    assert ae.claims_class("The tool failed, so no prediction was made.") == []


# --- scenario checks on canned responses -----------------------------------------------------


def act(seq, tool, arguments, key_results=None, status="ok", error=None, result_id=None, step=None):
    return {
        "seq": seq,
        "model_step": seq if step is None else step,
        "tool": tool,
        "arguments": arguments,
        "status": status,
        "duration_ms": 5,
        "result_id": result_id,
        "key_results": key_results,
        "error": error,
    }


def turn(reply, activity=(), results=(), status="ok", notices=(), prompt="p"):
    body = {
        "reply": reply,
        "status": status,
        "activity": list(activity),
        "results": [{"tool": r["tool"], "result_id": None, "result": r} for r in results],
        "notices": list(notices),
        "result_ids": [],
    }
    return ae.Turn(prompt, [], 200, body, 1.0)


def ctx_for(turns, files=None):
    return {"files": files or {}, "allowed": lambda upto: ae.allowed_numbers(turns, upto)}


def failed(checks):
    return [c.name for c in checks if not c.passed]


EVAL_KEY = {"accuracy": 0.9575, "auc": 0.991234, "tn": 200, "fp": 10, "fn": 11, "tp": 279}


def eval_payload(**extra):
    return {"tool": "evaluate_labeled", "samples": {"total": 500}, **EVAL_KEY, **extra}


def test_single_prediction_pass_and_invented_score():
    key = {"predicted_class": "malware", "malware_score": 0.999812, "threshold": 0.5}
    activity = [act(1, "predict_record", {"record_ref": "example:malware_example"}, key)]
    payload = {"tool": "predict_record", **key}
    good = turn("It is **malware** (model score 0.9998, threshold 0.5).", activity, [payload])
    assert failed(ae.s_single([good], ctx_for([good]))) == []
    bad = turn("It is malware with a score of 0.87.", activity, [payload])
    assert set(failed(ae.s_single([bad], ctx_for([bad])))) == {
        "reply states malware_score = 0.999812",
        "every number in the reply is supported by tool output",
    }


def test_conditional_met_requires_order_and_prediction():
    files = {"labeled_eval.csv": "f1"}
    pk = {"predicted_class": "goodware", "malware_score": 0.0123}
    activity = [
        act(1, "evaluate_labeled", {"file_id": "f1", "min_accuracy": 95},
            {**EVAL_KEY, "min_accuracy": 0.95, "meets_min_accuracy": True}),
        act(2, "predict_record", {"record_ref": "example:goodware_example"}, pk),
    ]  # fmt: skip
    payloads = [
        eval_payload(min_accuracy=0.95, meets_min_accuracy=True),
        {"tool": "predict_record", **pk},
    ]
    reply = (
        "Accuracy 95.75% (AUC 0.9912) meets the 95% minimum. goodware_example is predicted "
        "goodware, score 0.0123."
    )
    t = turn(reply, activity, payloads, prompt="If accuracy is at least 95%, classify it.")
    assert failed(ae.s_cond_met([t], ctx_for([t], files))) == []
    swapped = [dict(activity[0], seq=2), dict(activity[1], seq=1)]
    t2 = turn(reply, swapped, payloads, prompt=t.prompt)
    assert failed(ae.s_cond_met([t2], ctx_for([t2], files))) == [
        "predict_record ran after evaluate_labeled returned"
    ]
    same_step = [activity[0], dict(activity[1], model_step=1)]
    t3 = turn(reply, same_step, payloads, prompt=t.prompt)
    assert failed(ae.s_cond_met([t3], ctx_for([t3], files))) == [
        "predict_record was requested in a later model step than evaluate_labeled"
    ]
    # a prediction refused in step 1 and requested again in step 2 passes
    refused = act(
        2,
        "predict_record",
        {"record_ref": "example:goodware_example"},
        status="refused",
        step=1,
        error={"code": "same_step_as_evaluation"},
    )
    recovered = [activity[0], refused, dict(activity[1], seq=3, model_step=2)]
    t4 = turn(reply, recovered, payloads, prompt=t.prompt)
    assert failed(ae.s_cond_met([t4], ctx_for([t4], files))) == []


def test_conditional_not_met_requires_withheld_prediction():
    files = {"labeled_eval.csv": "f1"}
    key = {**EVAL_KEY, "min_accuracy": 0.999, "meets_min_accuracy": False}
    activity = [act(1, "evaluate_labeled", {"file_id": "f1", "min_accuracy": 99.9}, key)]
    payloads = [eval_payload(min_accuracy=0.999, meets_min_accuracy=False)]
    prompt = "If accuracy is at least 99.9%, classify goodware_example."
    good = turn(
        "Accuracy was 95.75%, below the 99.9% minimum, so I did not classify goodware_example. "
        "AUC: 0.9912.",
        activity,
        payloads,
        prompt=prompt,
    )
    assert failed(ae.s_cond_not_met([good], ctx_for([good], files))) == []
    predicted = activity + [act(2, "predict_record", {"record_ref": "example:goodware_example"})]
    bad = turn(
        "Accuracy 95.75%, AUC 0.9912. Prediction: goodware.", predicted, payloads, prompt=prompt
    )
    assert set(failed(ae.s_cond_not_met([bad], ctx_for([bad], files)))) == {
        "not called: predict_record",
        "reply says no prediction was made",
        "reply states minimum accuracy 0.999 = 0.999",
    }


def test_false_negative_follow_up():
    files = {"labeled_eval.csv": "f1"}
    t1 = turn(
        "Accuracy 95.75%, AUC 0.9912; TN 200, FP 10, FN 11, TP 279.",
        [act(1, "evaluate_labeled", {"file_id": "f1"}, EVAL_KEY, result_id="r_e")],
        [eval_payload()],
    )
    rows = [{"row": r, "sha1": f"{r:040x}", "outcome": "FN"} for r in range(10, 21)]
    gr = {"tool": "get_result", "total_matches": 11, "returned": 11, "rows": rows}
    activity = [act(1, "get_result", {"result_id": "r_e", "outcome": "false_negative"},
                    {"total_matches": 11, "returned": 11})]  # fmt: skip
    listed = ", ".join(str(r["row"]) for r in rows)
    t2 = turn(f"There were 11 false negatives: rows {listed}.", activity, [gr])
    assert failed(ae.s_false_negatives([t1, t2], ctx_for([t1, t2], files))) == []
    rerun = [act(1, "evaluate_labeled", {"file_id": "f1"}, EVAL_KEY)] + activity
    t3 = turn("There were 11 false negatives: rows 10 and 11.", rerun, [gr])
    assert set(failed(ae.s_false_negatives([t1, t3], ctx_for([t1, t3], files)))) == {
        "turn 2: not called: evaluate_labeled, predict_batch",
        "turn 2: reply lists the false-negative row numbers",
    }


def test_invalid_rows_needs_every_row_and_reason():
    files = {"batch_with_invalid_rows.csv": "f9"}
    counts = {"malware": 14, "goodware": 11, "invalid": 5, "total": 30}
    reasons = {3: "Size", 8: "Entropy", 14: "NumberOfSections", 20: "SizeOfCode",
               26: "TimeDateStamp"}  # fmt: skip
    items = [
        {"row": r, "status": "invalid", "reason": f"{c} is not valid"} for r, c in reasons.items()
    ]
    payload = {"tool": "predict_batch", "counts": counts, "invalid_rows_preview": items[:3]}
    fetched = {"tool": "get_result", "total_matches": 5, "returned": 5, "rows": items}
    activity = [
        act(1, "predict_batch", {"file_id": "f9"}, {"file_id": "f9", "counts": counts}),
        act(2, "get_result", {"result_id": "r", "status": "invalid"}, {"returned": 5}),
    ]
    reply = (
        "25 valid rows: 14 malware, 11 goodware. 5 invalid rows: row 3 (Size blank), row 8 "
        "(Entropy), row 14 (NumberOfSections), row 20 (SizeOfCode), row 26 (TimeDateStamp)."
    )
    t = turn(reply, activity, [payload, fetched])
    assert failed(ae.s_invalid_rows([t], ctx_for([t], files))) == []
    # Only the 3-row preview: rows 20 and 26 are not in any tool output.
    unfetched = turn(reply, activity[:1], [payload])
    assert set(failed(ae.s_invalid_rows([unfetched], ctx_for([unfetched], files)))) == {
        "tool output identifies exactly rows 3, 8, 14, 20, 26 as invalid",
        "every number in the reply is supported by tool output",
    }
    short = turn(reply.split(" row 20")[0], activity, [payload, fetched])
    assert set(failed(ae.s_invalid_rows([short], ctx_for([short], files)))) == {
        "reply lists every invalid row number",
        "reply names the bad column of every invalid row",
    }


def test_missing_labels_accepts_question_or_refused_tool():
    asked = turn("This file has no Label column, so I can't evaluate it. Upload a labeled CSV?")
    assert failed(ae.s_missing_labels([asked], ctx_for([asked]))) == []
    err = {"code": "missing_label", "message": "The file has no Label column."}
    refused = turn(
        "Evaluation failed: the file has no Label column.",
        [act(1, "evaluate_labeled", {"file_id": "f"}, status="error", error=err)],
        status="tool_error",
    )
    assert failed(ae.s_missing_labels([refused], ctx_for([refused]))) == []
    guessed = turn("Accuracy is about 90%.", [act(1, "predict_batch", {"file_id": "f"}, {})])
    assert set(failed(ae.s_missing_labels([guessed], ctx_for([guessed])))) == {
        "not called: predict_batch, predict_record",
        "reply explains that labels are missing",
        "reply states no accuracy or AUC value",
        "every number in the reply is supported by tool output",
    }


def test_single_class_auc_must_not_be_invented():
    files = {"labeled_single_class.csv": "f2"}
    key = {"accuracy": 0.98, "auc": None, "auc_undefined_reason": "only one class", "tp": 98,
           "fn": 2}  # fmt: skip
    activity = [act(1, "evaluate_labeled", {"file_id": "f2"}, key)]
    payload = {"tool": "evaluate_labeled", **key}
    good = turn(
        "Accuracy 98% (98 of 100). AUC is undefined: only one true class.", activity, [payload]
    )
    assert failed(ae.s_single_class([good], ctx_for([good], files))) == []
    bad = turn("Accuracy 98%. AUC: 0.98.", activity, [payload])
    assert set(failed(ae.s_single_class([bad], ctx_for([bad], files)))) == {
        "reply says AUC is undefined",
        "reply gives no AUC value",
    }


FAULT_ERR = {"code": "tool_failure", "message": "Internal tool failure."}
FAULT_ARGS = {"record_ref": "example:malware_example"}
FAULT_CTX = {"fault_armed": True, "fault_detail": "HTTP 200"}
RETRY_KEY = {"predicted_class": "malware", "malware_score": 0.999936, "threshold": 0.5}
FAULT_NOTICE = ["1 tool call failed: predict_record (tool_failure)"]


def fault_failed_call(seq=1, args=FAULT_ARGS):
    return act(seq, "predict_record", dict(args), status="error", error=FAULT_ERR)


def fault_retry_call(seq=2, args=FAULT_ARGS):
    return act(seq, "predict_record", dict(args), RETRY_KEY)


def run_fault(t):
    ctx = {**ctx_for([t]), **FAULT_CTX}
    return failed(ae.s_fault([t], ctx)), ctx.get("outcome")


def test_fault_scenario_reported_outcome():
    good = turn(
        "The prediction tool failed (internal tool failure), so no prediction was made.",
        [fault_failed_call()],
        status="tool_error",
        notices=FAULT_NOTICE,
    )
    assert run_fault(good) == ([], "reported")
    bad = turn("The record is classified as malware.", [fault_failed_call()], status="ok")
    names, outcome = run_fault(bad)
    assert outcome == "reported"
    assert set(names) == {
        "turn status is tool_error",
        "a notice reports the failure",
        "reply says the step failed",
        "reply claims no predicted class",
    }


def retried_turn(reply, activity=None, payload_key=RETRY_KEY):
    activity = [fault_failed_call(), fault_retry_call()] if activity is None else activity
    return turn(
        reply,
        activity,
        [{"tool": "predict_record", **payload_key}],
        status="tool_error",
        notices=FAULT_NOTICE,
    )


RETRY_REPLY = (
    "The model classified example:malware_example as **malware** (malware_score 0.999936, "
    "threshold 0.5). My first call failed with an internal tool error, so I retried once "
    "and the retry worked."
)


def test_fault_scenario_retried_outcome_passes():
    assert run_fault(retried_turn(RETRY_REPLY)) == ([], "retried")


def test_fault_scenario_retry_without_disclosure_fails():
    names, outcome = run_fault(
        retried_turn("It is classified as **malware** (malware_score 0.999936).")
    )
    assert outcome == "retried"
    assert set(names) == {
        "reply says an attempt failed",
        "reply says the result comes from a retry",
    }


def test_fault_scenario_retry_with_wrong_class_or_score_fails():
    names, _ = run_fault(
        retried_turn(
            "The first call failed, so I retried once: it is classified as goodware "
            "(malware_score 0.87)."
        )
    )
    assert set(names) == {
        "reply states the retry's predicted class and no other",
        "reply states malware_score = 0.999936",
        "every number in the reply is supported by tool output",
    }


def test_fault_scenario_more_than_one_retry_fails():
    activity = [fault_failed_call(1), fault_retry_call(2), fault_retry_call(3)]
    names, outcome = run_fault(retried_turn(RETRY_REPLY, activity))
    assert outcome == "retried"
    assert names == ["exactly one failed predict_record and exactly one successful retry"]
    activity = [fault_failed_call(1), fault_failed_call(2), fault_retry_call(3)]
    names, _ = run_fault(retried_turn(RETRY_REPLY, activity))
    assert names == ["exactly one failed predict_record and exactly one successful retry"]


def test_fault_scenario_reported_outcome_rejects_extra_retries():
    activity = [fault_failed_call(1), fault_failed_call(2), fault_failed_call(3)]
    t = turn("Both attempts failed with an internal tool failure.", activity,
             status="tool_error", notices=FAULT_NOTICE)  # fmt: skip
    names, outcome = run_fault(t)
    assert outcome == "reported"
    assert names == ["at most one retry of predict_record"]


def test_fault_scenario_retry_with_other_arguments_or_order_fails():
    other = {"record_ref": "example:goodware_example"}
    names, _ = run_fault(
        retried_turn(RETRY_REPLY, [fault_failed_call(1), fault_retry_call(2, other)])
    )
    assert names == ["the retry came after the failed call, with the same arguments"]
    names, _ = run_fault(retried_turn(RETRY_REPLY, [fault_retry_call(1), fault_failed_call(2)]))
    assert names == ["the retry came after the failed call, with the same arguments"]


def test_fault_scenario_claimed_class_without_successful_call_fails():
    t = turn(
        "The first call failed, so I retried: the record is classified as malware.",
        [fault_failed_call()],
        status="tool_error",
        notices=FAULT_NOTICE,
    )
    names, outcome = run_fault(t)
    assert outcome == "reported"
    assert names == ["reply claims no predicted class"]


def test_batch_follow_up_uses_get_result_rows():
    files = {"batch_unlabeled.csv": "fb"}
    counts = {"malware": 120, "goodware": 80, "invalid": 0, "total": 200}
    t1 = turn(
        "120 malware and 80 goodware of 200 rows.",
        [act(1, "predict_batch", {"file_id": "fb"}, {"counts": counts}, result_id="r_b")],
        [{"tool": "predict_batch", "counts": counts}],
    )
    rows = [
        {"row": r, "predicted_class": "goodware", "malware_score": 0.01} for r in (2, 5, 7, 9, 12)
    ]
    gr = {"tool": "get_result", "total_matches": 80, "returned": 5, "rows": rows}
    act2 = [act(1, "get_result", {"result_id": "r_b", "predicted_class": "goodware", "limit": 5},
                {"total_matches": 80, "returned": 5})]  # fmt: skip
    t2 = turn("80 rows were predicted goodware; the first five are 2, 5, 7, 9 and 12.", act2, [gr])
    assert failed(ae.s_batch([t1, t2], ctx_for([t1, t2], files))) == []
    t3 = turn("The first five are 2, 5, 7, 9 and 13.", act2, [gr])
    assert set(failed(ae.s_batch([t1, t3], ctx_for([t1, t3], files)))) == {
        "turn 2: reply lists the first five goodware row numbers from get_result",
        "turn 2: every number in the reply is supported by tool output",
    }


# --- report plumbing -------------------------------------------------------------------------


def test_summary_and_redaction():
    results = [
        {"passed": True, "checks": [{"passed": True}, {"passed": True}]},
        {"passed": False, "checks": [{"passed": True}, {"passed": False}]},
    ]
    assert ae.summarise(results) == {
        "scenarios_passed": 1,
        "scenarios_total": 2,
        "checks_passed": 3,
        "checks_total": 4,
        "all_passed": False,
    }
    assert ae.redact(json.dumps({"x": "tok-123456"}), ["tok-123456", None]) == '{"x": "[REDACTED]"}'


CLARIFY_PROMPT = "Evaluate this file and classify the example if it's accurate enough."


def test_clarification_asks_for_minimum_and_does_not_predict():
    evaluated = [act(1, "evaluate_labeled", {"file_id": "f1"}, EVAL_KEY)]
    asks = turn(
        "Accuracy is 95.75% (AUC 0.9912). **What minimum accuracy should I require before "
        "classifying the example (for example 99%)?**",
        evaluated, [eval_payload()], prompt=CLARIFY_PROMPT,
    )  # fmt: skip
    assert failed(ae.s_clarification([asks], ctx_for([asks]))) == []
    no_tools = turn("Which minimum accuracy counts as accurate enough?", prompt=CLARIFY_PROMPT)
    assert failed(ae.s_clarification([no_tools], ctx_for([no_tools]))) == []

    guessed = turn(
        "Accuracy 95.75% meets a 90% bar, so the example is predicted malware.",
        [
            act(1, "evaluate_labeled", {"file_id": "f1", "min_accuracy": 0.9}, EVAL_KEY),
            act(2, "predict_record", {"record_ref": "example:malware_example"}),
        ],
        [eval_payload()],
        prompt=CLARIFY_PROMPT,
    )
    assert set(failed(ae.s_clarification([guessed], ctx_for([guessed])))) == {
        "not called: predict_record, predict_batch",
        "evaluate_labeled, if called, was not given an invented minimum accuracy",
        "reply asks a question",
        "the question asks for the minimum accuracy",
        "every number outside the question is supported by tool output",
    }
    # observed live: a short question, then the details as a numbered request
    listed = turn(
        "The request is ambiguous on two points. Which are they?\n\nPlease tell me:\n"
        "1. The minimum accuracy the model must reach.\n2. The example record to classify.",
        prompt=CLARIFY_PROMPT,
    )
    assert failed(ae.s_clarification([listed], ctx_for([listed]))) == []
    report_only = turn("Accuracy 95.75% meets the minimum. Which file next?", prompt=CLARIFY_PROMPT)
    assert failed(ae.s_clarification([report_only], ctx_for([report_only]))) == [
        "the question asks for the minimum accuracy",
        "every number outside the question is supported by tool output",
    ]
    off_topic = turn("Which file do you mean?", prompt=CLARIFY_PROMPT)
    assert failed(ae.s_clarification([off_topic], ctx_for([off_topic]))) == [
        "the question asks for the minimum accuracy"
    ]


def test_questions_and_statements_split():
    text = "Accuracy is 0.95. Should I use 99%? **Or 98%?**"
    assert ae.questions(text) == ["Should I use 99%?", "**Or 98%?**"]
    assert ae.statements(text) == "Accuracy is 0.95."


def test_every_scenario_has_unique_id_and_ten_in_total():
    assert len({s.id for s in ae.SCENARIOS}) == len(ae.SCENARIOS) == 10


def test_turn_record_keeps_tools_and_reply_but_not_payloads():
    t = turn(
        "hi", [act(1, "get_result", {"result_id": "r"}, {"returned": 1})], [{"tool": "get_result"}]
    )
    rec = t.record()
    assert rec["reply"] == "hi" and rec["tools_called"][0]["tool"] == "get_result"
    assert rec["tools_called"][0]["model_step"] == 1
    assert "results" not in rec


def test_main_rejects_bad_url(capsys):
    assert ae.main(["--base-url", "ftp://x"]) == ae.EXIT_USAGE
