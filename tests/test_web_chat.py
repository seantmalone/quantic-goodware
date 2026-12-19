"""Agent requests through the application boundary (/api/chat) with a scripted AI model.

Covers batch prediction and labeled evaluation end to end (JSON, stored result, HTML result
page, CSV download), both branches of the conditional task, missing labels, a single-class
file, a tool failure via the fault route, history rebuild on reload and HTML escaping.
"""

import html
import io
import json
import re

import pandas as pd

from conftest import ADMIN_TOKEN, session_id_of, upload
from goodware.agent.chat_model import last_tool_results, text_reply, tool_calls
from goodware.tools.fakes import csv_bytes, make_rows


def attach(client, sample):
    return client.post(f"/api/samples/{sample}").json["file_id"]


def chat(client, message, attachments=()):
    response = client.post("/api/chat", json={"message": message, "attachments": list(attachments)})
    assert response.status_code == 200, response.data
    return response.json


def transcript_of(page_html: str) -> list:
    match = re.search(
        r'<script id="transcript-data" type="application/json">(.*?)</script>', page_html, re.S
    )
    assert match
    return json.loads(match.group(1))


def test_batch_prediction_end_to_end(world):
    client = world.client()
    file_id = attach(client, "batch_unlabeled.csv")
    world.chat.add(
        tool_calls(("predict_batch", {"file_id": file_id})),
        lambda messages: text_reply(
            f"{last_tool_results(messages)[0]['counts']['malware']} rows are predicted malware."
        ),
    )
    turn = chat(client, "Classify every row of the attached file.", [file_id])

    assert turn["status"] == "ok" and turn["notices"] == []
    assert turn["reply"] == "4 rows are predicted malware."
    (activity,) = turn["activity"]
    assert activity["tool"] == "predict_batch"
    assert activity["arguments"] == {"file_id": file_id}
    assert activity["status"] == "ok"
    (result,) = turn["results"]
    payload = result["result"]
    assert payload["counts"] == {"malware": 4, "goodware": 4, "invalid": 0, "total": 8}
    result_id = result["result_id"]
    assert turn["result_ids"] == [result_id]

    # The file contents never reached the AI model: only ids and summaries.
    first_request = world.chat.calls[0]["messages"][-1]["content"]
    assert file_id in first_request[0]["text"]
    assert "kernel32.dll" not in json.dumps(world.chat.calls[0]["messages"])

    sid = session_id_of(client)
    stored = world.store.load_result(sid, result_id)
    assert stored["kind"] == "batch"
    assert stored["summary"]["counts"]["malware"] == 4

    page = client.get(f"/results/{result_id}")
    assert page.status_code == 200
    text = page.data.decode()
    assert "Batch prediction" in text
    assert "predicted malware" in text
    assert text.count('<tr class="') == 8  # every row is listed
    malware_only = client.get(f"/results/{result_id}?show=malware").data.decode()
    assert malware_only.count('<tr class="') == 4

    with client.get(f"/results/{result_id}.csv") as download:
        assert download.status_code == 200
        assert "attachment" in download.headers["Content-Disposition"]
        table = pd.read_csv(io.BytesIO(download.data))
    assert list(table["row"]) == list(range(1, 9))
    assert (table["predicted_class"] == "malware").sum() == 4


def test_labeled_evaluation_end_to_end_with_prediction_permitted(world):
    client = world.client()
    file_id = attach(client, "labeled_eval.csv")

    def decide(messages):
        (result,) = last_tool_results(messages)
        if result.get("meets_min_accuracy") is True:
            return tool_calls(("predict_record", {"record_ref": "example:malware_example"}))
        return text_reply("No prediction: accuracy below the minimum.")

    world.chat.add(
        tool_calls(("evaluate_labeled", {"file_id": file_id, "min_accuracy": 90})),
        decide,
        text_reply("Accuracy 0.9 met the 90% minimum; the example is predicted malware."),
    )
    turn = chat(client, "Evaluate; if accuracy >= 90% classify example:malware_example.", [file_id])

    assert turn["status"] == "ok"
    assert [a["tool"] for a in turn["activity"]] == ["evaluate_labeled", "predict_record"]
    assert [a["model_step"] for a in turn["activity"]] == [1, 2]  # /api/chat JSON carries it
    evaluation = turn["results"][0]["result"]
    assert evaluation["accuracy"] == 0.9
    assert evaluation["min_accuracy"] == 0.9
    assert evaluation["meets_min_accuracy"] is True
    assert (evaluation["tn"], evaluation["fp"], evaluation["fn"], evaluation["tp"]) == (8, 1, 1, 10)
    assert evaluation["confusion_matrix"]["true_malware"]["predicted_goodware"] == 1
    assert turn["results"][1]["result"]["predicted_class"] == "malware"

    page = client.get(f"/results/{evaluation['result_id']}").data.decode()
    assert "Labeled evaluation" in page
    assert "90.00%" in page
    assert "Confusion matrix" in page
    assert ">met<" in page
    fn_rows = client.get(f"/results/{evaluation['result_id']}?show=FN").data.decode()
    assert fn_rows.count('<tr class="') == 1
    assert "outcome-FN" in fn_rows
    with client.get(f"/results/{evaluation['result_id']}.csv") as download:
        table = pd.read_csv(io.BytesIO(download.data))
    assert sorted(table["outcome"].value_counts().items()) == [
        ("FN", 1), ("FP", 1), ("TN", 8), ("TP", 10)
    ]  # fmt: skip


def test_conditional_prediction_withheld(world):
    client = world.client()
    file_id = attach(client, "labeled_eval.csv")
    world.chat.add(
        tool_calls(("evaluate_labeled", {"file_id": file_id, "min_accuracy": 98})),
        lambda messages: (
            tool_calls(("predict_record", {"record_ref": "example:malware_example"}))
            if last_tool_results(messages)[0]["meets_min_accuracy"]
            else text_reply("Accuracy 0.9 is below 0.98, so no prediction was made.")
        ),
    )
    turn = chat(client, "Evaluate; classify example:malware_example only if >= 98%.", [file_id])
    assert [a["tool"] for a in turn["activity"]] == ["evaluate_labeled"]
    assert turn["results"][0]["result"]["meets_min_accuracy"] is False
    assert "no prediction" in turn["reply"]


def test_follow_up_about_false_negatives_uses_get_result(world):
    client = world.client()
    file_id = attach(client, "labeled_eval.csv")
    world.chat.add(
        tool_calls(("evaluate_labeled", {"file_id": file_id})),
        text_reply("Evaluated."),
    )
    first = chat(client, "Evaluate it.", [file_id])
    result_id = first["result_ids"][0]
    world.chat.add(
        tool_calls(("get_result", {"result_id": result_id, "outcome": "false_negative"})),
        text_reply("There is 1 false negative: row 2."),
    )
    second = chat(client, "How many false negatives?")
    (rows,) = second["results"]
    assert rows["result"]["total_matches"] == 1
    assert rows["result"]["rows"][0]["row"] == 2
    # The follow-up saw the earlier turn: history is kept in the session.
    assert any("Evaluated." in json.dumps(m) for m in world.chat.calls[-1]["messages"][:-1])


def test_missing_labels(world):
    client = world.client()
    file_id = attach(client, "unlabeled_for_eval.csv")
    world.chat.add(
        tool_calls(("evaluate_labeled", {"file_id": file_id})),
        text_reply("That file has no Label column; please upload a labeled CSV."),
    )
    turn = chat(client, "Evaluate the model on this file.", [file_id])
    assert turn["status"] == "tool_error"
    assert turn["results"] == []
    (activity,) = turn["activity"]
    assert activity["status"] == "error"
    assert activity["error"]["code"] == "missing_label"
    assert any("missing_label" in n for n in turn["notices"])


def test_single_class_evaluation(world):
    client = world.client()
    file_id = attach(client, "labeled_single_class.csv")
    world.chat.add(
        tool_calls(("evaluate_labeled", {"file_id": file_id})),
        text_reply("AUC is undefined because only malware rows are present; accuracy is 1.0."),
    )
    turn = chat(client, "Evaluate it.", [file_id])
    result = turn["results"][0]["result"]
    assert result["auc"] is None
    assert "only one true class" in result["auc_undefined_reason"]
    assert result["accuracy"] == 1.0
    page = client.get(f"/results/{result['result_id']}").data.decode()
    assert "undefined" in page
    assert "only one true class" in page


def test_invalid_rows_are_reported_not_dropped(world):
    client = world.client()
    file_id = attach(client, "batch_with_invalid_rows.csv")
    world.chat.add(tool_calls(("predict_batch", {"file_id": file_id})), text_reply("Done."))
    turn = chat(client, "Classify every row.", [file_id])
    counts = turn["results"][0]["result"]["counts"]
    assert counts == {"malware": 1, "goodware": 1, "invalid": 2, "total": 4}
    result_id = turn["result_ids"][0]
    invalid = client.get(f"/results/{result_id}?show=invalid").data.decode()
    assert "Size: empty (must be an integer)" in invalid
    assert "Entropy: &#39;high&#39; is not a number" in invalid


def test_tool_failure_via_fault_route_reports_failure(world):
    client = world.client()
    file_id = attach(client, "batch_unlabeled.csv")
    armed = client.post("/api/admin/fault", headers={"X-Admin-Token": ADMIN_TOKEN})
    assert armed.status_code == 200
    world.chat.add(
        tool_calls(("predict_batch", {"file_id": file_id})),
        text_reply("The batch prediction failed, so I have no results to report."),
    )
    turn = chat(client, "Classify every row.", [file_id])

    assert turn["status"] == "tool_error"
    assert turn["results"] == [] and turn["result_ids"] == []
    (activity,) = turn["activity"]
    assert activity["status"] == "error"
    assert activity["error"]["code"] == "tool_failure"
    assert activity["key_results"] is None and activity["result_id"] is None
    (notice,) = [n for n in turn["notices"] if "tool call failed" in n]
    assert notice.count("No result was produced") == 1
    assert notice.endswith("No result was produced for this call.")
    assert "counts" not in json.dumps(turn)
    # The model was told about the failure (is_error) and saw no success payload.
    sent = world.chat.calls[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True
    assert json.loads(sent["content"])["ok"] is False
    # Nothing was stored for the session.
    assert not list((world.store.session_dir(session_id_of(client)) / "results").iterdir())


def test_history_is_rebuilt_on_reload(world):
    client = world.client()
    file_id = attach(client, "labeled_eval.csv")
    world.chat.add(tool_calls(("evaluate_labeled", {"file_id": file_id})), text_reply("Done."))
    turn = chat(client, "Evaluate the attached file.", [file_id])
    entries = transcript_of(client.get("/").data.decode())
    assert len(entries) == 1
    entry = entries[0]
    assert entry["user"]["text"] == "Evaluate the attached file."
    assert entry["user"]["attachments"][0]["file_id"] == file_id
    assert entry["user"]["attachments"][0]["filename"] == "labeled_eval.csv"
    assert entry["turn"]["reply"] == "Done."
    assert entry["turn"]["activity"][0]["tool"] == "evaluate_labeled"
    assert entry["turn"]["results"][0]["result_id"] == turn["result_ids"][0]
    # A fresh client in another session sees nothing.
    other = world.client()
    assert transcript_of(other.get("/").data.decode()) == []


def test_hostile_model_reply_is_not_rendered_as_html(world):
    client = world.client()
    hostile = '<img src=x onerror="alert(1)"><script>alert(2)</script></script>'
    world.chat.add(text_reply(hostile))
    turn = chat(client, "hello")
    assert turn["reply"] == hostile  # JSON carries text; the page renders it as text
    page = client.get("/").data.decode()
    assert "<img src=x" not in page
    assert "<script>alert(2)" not in page
    assert transcript_of(page)[0]["turn"]["reply"] == hostile


def test_hostile_cell_value_is_escaped_on_result_page(world):
    client = world.client()
    rows = make_rows([1, 0])
    rows[0]["Entropy"] = "<script>alert(1)</script>"
    rows[1]["SHA1"] = '"><img src=x onerror=alert(1)>'
    file_id = upload(client, "evil<b>.csv", csv_bytes(rows, with_label=False)).json["file_id"]
    world.chat.add(tool_calls(("predict_batch", {"file_id": file_id})), text_reply("Done."))
    turn = chat(client, "Classify every row.", [file_id])
    result_id = turn["result_ids"][0]
    page = client.get(f"/results/{result_id}").data.decode()
    assert "<script>alert" not in page
    assert "<img" not in page
    assert html.escape("'<script>al") in page or "&lt;script&gt;al" in page
    assert "evil_b_.csv" in page  # file names are sanitised when stored
    chat_page = client.get("/").data.decode()
    assert "<script>alert" not in chat_page


def test_clarifying_question_without_tools(world):
    client = world.client()
    world.chat.add(text_reply("Which file should I classify? None is attached."))
    turn = chat(client, "Classify my file.")
    assert turn["status"] == "ok"
    assert turn["activity"] == [] and turn["results"] == []
