"""The four agent tools as plain functions.

Each takes ``(model, store, session_id, args)`` with arguments already checked against the
tool's input schema, runs the production model in code, stores the full result under the
session, and returns a JSON-serialisable summary that stays small (about 4 KB or less;
``get_result`` at its maximum ``limit`` is capped at ``GET_RESULT_MAX_BYTES``). Expected
problems raise :class:`ToolError`; the dispatcher turns every failure into a structured
error result.

``malware_score`` is the model's P(malware) output. It ranks rows and is compared with the
threshold to give the class; it is not a calibrated confidence.
"""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goodware.data.schema import CLASS_NAMES, POSITIVE_CLASS
from goodware.data.validation import (
    FileValidationError,
    RecordValidationError,
    ValidatedFile,
    display_identifier,
    validate_csv,
    validate_record,
)

from . import metrics
from .model_api import PredictiveModel
from .store import SessionStore, StoreError

SCORE_NOTE = "malware_score is the model's P(malware) score, not a calibrated confidence."
DOWNLOAD_PATH_TEMPLATE = "/results/{result_id}.csv"
FIRST_ROWS = 5
INVALID_PREVIEW = 10
GET_RESULT_DEFAULT_LIMIT = 20
GET_RESULT_MAX_LIMIT = 50
GET_RESULT_MAX_BYTES = 6000
SCORE_DECIMALS = 6
INFER_CHUNK_ROWS = 500

EXAMPLE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FILE_REF_RE = re.compile(r"^file:(?P<file_id>[^#\s]+)#(?P<row>\d{1,7})$")


class ToolError(Exception):
    """An expected tool failure reported to the model as ``{code, message}``."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


# --- helpers ---------------------------------------------------------------------------


def _infer(model: PredictiveModel, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Scores and classes from the model; both are the model's own output.

    Rows are scored in chunks of ``INFER_CHUNK_ROWS`` so the pipeline's TF-IDF matrices and
    token lists stay small; every step of the model works row by row, so the output is the
    same as one call over all rows.
    """
    if len(features) == 0:
        return np.array([], dtype=float), np.array([], dtype=int)
    score_parts, class_parts = [], []
    for start in range(0, len(features), INFER_CHUNK_ROWS):
        chunk = features.iloc[start : start + INFER_CHUNK_ROWS]
        score_parts.append(np.asarray(model.predict_proba(chunk), dtype=float).reshape(-1))
        class_parts.append(np.asarray(model.predict(chunk)).astype(int).reshape(-1))
    scores = np.concatenate(score_parts)
    classes = np.concatenate(class_parts)
    if len(scores) != len(features) or len(classes) != len(features):
        raise RuntimeError("model returned the wrong number of predictions")
    if not np.all(np.isfinite(scores)) or not set(classes.tolist()) <= set(CLASS_NAMES):
        raise RuntimeError("model returned invalid scores or class codes")
    return scores, classes


def _score(x: float) -> float:
    return round(float(x), SCORE_DECIMALS)


def _model_fields(model: PredictiveModel) -> dict[str, Any]:
    return {"model_version": model.info.model_version, "threshold": float(model.info.threshold)}


def _download_path(result_id: str) -> str:
    return DOWNLOAD_PATH_TEMPLATE.format(result_id=result_id)


def _load_file(
    store: SessionStore, session_id: str, file_id: str, *, use_label: bool
) -> ValidatedFile:
    try:
        data = store.read_upload(session_id, file_id)
    except StoreError as exc:
        raise ToolError(exc.code, exc.message) from None
    try:
        return validate_csv(
            data,
            use_label=use_label,
            max_rows=store.max_upload_rows,
            max_bytes=store.max_upload_bytes,
        )
    except FileValidationError as exc:
        raise ToolError(exc.issue.code, exc.issue.message) from None


def _filename(store: SessionStore, session_id: str, file_id: str) -> str:
    return store.upload_info(session_id, file_id).filename


def _invalid_preview(vf: ValidatedFile) -> list[dict[str, Any]]:
    out = []
    for i, status in enumerate(vf.status):
        if status == "invalid":
            out.append({"row": i + 1, "reason": vf.reasons[i]})
            if len(out) == INVALID_PREVIEW:
                break
    return out


def _table_csv(rows: list[dict[str, Any]], columns: list[str]) -> str:
    buf = io.StringIO()
    pd.DataFrame(rows, columns=columns).to_csv(buf, index=False)
    return buf.getvalue()


def _compact_row(row: dict[str, Any]) -> dict[str, Any]:
    """Drop empty fields so table previews stay small."""
    return {k: v for k, v in row.items() if v not in ("", None)}


# --- examples --------------------------------------------------------------------------


def list_examples(examples_dir: str | os.PathLike[str] | None) -> list[str]:
    """Names of built-in example records: ``<examples_dir>/<name>.json``."""
    if examples_dir is None or not Path(examples_dir).is_dir():
        return []
    return sorted(
        p.stem for p in Path(examples_dir).glob("*.json") if EXAMPLE_NAME_RE.match(p.stem)
    )


def load_example(examples_dir: str | os.PathLike[str] | None, name: str) -> dict[str, Any]:
    available = list_examples(examples_dir)
    if not EXAMPLE_NAME_RE.match(name) or name not in available:
        raise ToolError(
            "unknown_example", f"No built-in example named {name[:64]!r}. Available: {available}."
        )
    record = json.loads((Path(examples_dir) / f"{name}.json").read_text())  # type: ignore[arg-type]
    if not isinstance(record, dict):
        raise ToolError("invalid_example", f"Example {name!r} is not a JSON object.")
    return record


# --- tools -----------------------------------------------------------------------------


def predict_record(
    model: PredictiveModel,
    store: SessionStore,
    session_id: str,
    args: dict[str, Any],
    *,
    examples_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    record, ref = args.get("record"), args.get("record_ref")
    if (record is None) == (ref is None):
        raise ToolError(
            "invalid_arguments", "Provide exactly one of 'record' or 'record_ref', not both."
        )
    try:
        if record is not None:
            features = validate_record(record)
            source = "inline record"
        elif ref.startswith("example:"):
            name = ref.removeprefix("example:")
            features = validate_record(load_example(examples_dir, name))
            source = ref
        else:
            m = FILE_REF_RE.match(ref)
            if not m:
                raise ToolError(
                    "invalid_record_ref",
                    "record_ref must be 'example:<name>' or 'file:<file_id>#<row>' "
                    "(row = 1-based data row).",
                )
            file_id, row = m["file_id"], int(m["row"])
            vf = _load_file(store, session_id, file_id, use_label=False)
            if not 1 <= row <= vf.n_rows:
                raise ToolError(
                    "row_out_of_range", f"Row {row} does not exist; the file has {vf.n_rows} rows."
                )
            if vf.status[row - 1] != "valid":
                raise ToolError("invalid_row", f"Row {row} is invalid: {vf.reasons[row - 1]}")
            features = vf.features.loc[[row - 1]]
            source = f"file {file_id}, row {row}"
    except RecordValidationError as exc:
        raise ToolError("invalid_record", f"The record does not match the schema: {exc}") from None

    scores, classes = _infer(model, features)
    code = int(classes[0])
    payload = {
        "tool": "predict_record",
        "source": source,
        "sha1": display_identifier(features.iloc[0]["SHA1"]),
        "predicted_class": CLASS_NAMES[code],
        "predicted_code": code,
        "malware_score": _score(scores[0]),
        **_model_fields(model),
        "note": SCORE_NOTE,
    }
    table = _table_csv(
        [
            {k: payload[k] for k in ("source", "sha1", "predicted_class", "predicted_code")}
            | {"malware_score": payload["malware_score"]}
        ],
        ["source", "sha1", "predicted_class", "predicted_code", "malware_score"],
    )
    result_id = store.save_result(session_id, {"kind": "prediction", "summary": payload}, table)
    return {**payload, "result_id": result_id}


BATCH_COLUMNS = [
    "row", "sha1", "status", "predicted_class", "predicted_code", "malware_score", "reason"
]  # fmt: skip


def predict_batch(
    model: PredictiveModel, store: SessionStore, session_id: str, args: dict[str, Any]
) -> dict[str, Any]:
    file_id = args["file_id"]
    vf = _load_file(store, session_id, file_id, use_label=False)
    scores, classes = _infer(model, vf.features)
    by_pos = {pos: k for k, pos in enumerate(vf.features.index)}
    rows = []
    for i in range(vf.n_rows):
        row: dict[str, Any] = {"row": i + 1, "sha1": vf.sha1(i), "status": vf.status[i]}
        if i in by_pos:
            k = by_pos[i]
            row |= {
                "predicted_class": CLASS_NAMES[int(classes[k])],
                "predicted_code": int(classes[k]),
                "malware_score": _score(scores[k]),
                "reason": "",
            }
        else:
            row |= {"predicted_class": "", "predicted_code": "", "malware_score": "",
                    "reason": vf.reasons[i]}  # fmt: skip
        rows.append(row)
    n_mal = int(np.sum(classes == POSITIVE_CLASS))
    counts = {
        "malware": n_mal,
        "goodware": int(len(classes) - n_mal),
        "invalid": vf.n_invalid,
        "total": vf.n_rows,
    }
    summary = {
        "tool": "predict_batch",
        "file_id": file_id,
        "filename": _filename(store, session_id, file_id),
        "counts": counts,
        "invalid_row_handling": "Invalid rows are kept with status 'invalid' and a reason; "
        "they get no prediction and are counted under 'invalid'.",
        "label_ignored": vf.label_ignored,
        **_model_fields(model),
        "note": SCORE_NOTE,
    }
    if vf.label_ignored:
        summary["label_note"] = vf.notes[0]
    result_id = store.save_result(
        session_id, {"kind": "batch", "summary": summary}, _table_csv(rows, BATCH_COLUMNS)
    )
    payload = {
        **summary,
        "result_id": result_id,
        "download_path": _download_path(result_id),
        "first_rows": [_compact_row(r) for r in rows[:FIRST_ROWS]],
        "invalid_rows_preview": _invalid_preview(vf),
    }
    if vf.n_rows > FIRST_ROWS:
        payload["more_rows"] = (
            f"{vf.n_rows - FIRST_ROWS} more rows are stored: use get_result with this result_id."
        )
    return payload


EVAL_COLUMNS = [
    "row", "sha1", "status", "true_label", "true_class", "predicted_class", "predicted_code",
    "malware_score", "outcome", "reason",
]  # fmt: skip


def evaluate_labeled(
    model: PredictiveModel, store: SessionStore, session_id: str, args: dict[str, Any]
) -> dict[str, Any]:
    file_id = args["file_id"]
    minimum = None
    if args.get("min_accuracy") is not None:
        try:
            minimum = metrics.parse_min_accuracy(args["min_accuracy"])
        except ValueError as exc:
            raise ToolError("invalid_min_accuracy", str(exc)) from None
    vf = _load_file(store, session_id, file_id, use_label=True)
    if vf.n_valid == 0:
        preview = "; ".join(f"row {p['row']}: {p['reason']}" for p in _invalid_preview(vf))
        raise ToolError(
            "no_valid_rows",
            f"All {vf.n_rows} rows are invalid, so nothing can be evaluated. {preview}",
        )
    assert vf.labels is not None
    y_true = vf.labels
    scores, classes = _infer(model, vf.features)
    counts = metrics.confusion_counts(y_true, classes)
    correct, evaluated = metrics.accuracy(y_true, classes)
    auc, auc_reason = metrics.auc_or_reason(y_true, scores)
    outcomes = metrics.outcome_codes(y_true, classes)

    by_pos = {pos: k for k, pos in enumerate(vf.features.index)}
    rows = []
    for i in range(vf.n_rows):
        row: dict[str, Any] = {"row": i + 1, "sha1": vf.sha1(i), "status": vf.status[i]}
        if i in by_pos:
            k = by_pos[i]
            row |= {
                "true_label": int(y_true[k]),
                "true_class": CLASS_NAMES[int(y_true[k])],
                "predicted_class": CLASS_NAMES[int(classes[k])],
                "predicted_code": int(classes[k]),
                "malware_score": _score(scores[k]),
                "outcome": outcomes[k],
                "reason": "",
            }
        else:
            row |= dict.fromkeys(EVAL_COLUMNS[3:9], "") | {"reason": vf.reasons[i]}
        rows.append(row)

    n_true_mal = int(np.sum(y_true == POSITIVE_CLASS))
    summary: dict[str, Any] = {
        "tool": "evaluate_labeled",
        "file_id": file_id,
        "filename": _filename(store, session_id, file_id),
        "samples": {"total": vf.n_rows, "evaluated": evaluated, "invalid": vf.n_invalid},
        "true_class_counts": {
            CLASS_NAMES[0]: evaluated - n_true_mal,
            CLASS_NAMES[1]: n_true_mal,
        },
        "class_mapping": {str(k): v for k, v in CLASS_NAMES.items()},
        "positive_class": CLASS_NAMES[POSITIVE_CLASS],
        "confusion_matrix": metrics.named_confusion_matrix(counts),
        **counts,
        "correct": correct,
        "accuracy": round(correct / evaluated, 6),
        "auc": None if auc is None else round(auc, 6),
        **_model_fields(model),
    }
    if auc_reason:
        summary["auc_undefined_reason"] = auc_reason
    if minimum is not None:
        summary["min_accuracy"] = round(float(minimum), 6)
        summary["min_accuracy_input"] = args["min_accuracy"]
        summary["meets_min_accuracy"] = metrics.meets_minimum(correct, evaluated, minimum)
    result_id = store.save_result(
        session_id, {"kind": "evaluation", "summary": summary}, _table_csv(rows, EVAL_COLUMNS)
    )
    return {
        **summary,
        "result_id": result_id,
        "download_path": _download_path(result_id),
        "invalid_rows_preview": _invalid_preview(vf),
        "note": "Outcomes: TP/FN are true malware predicted malware/goodware; "
        "FP/TN are true goodware predicted malware/goodware. " + SCORE_NOTE,
    }


_INT_FIELDS = {"row", "predicted_code", "true_label"}
_FLOAT_FIELDS = {"malware_score"}


def _typed(record: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in record.items():
        if v == "":
            continue
        if k in _INT_FIELDS:
            out[k] = int(float(v))
        elif k in _FLOAT_FIELDS:
            out[k] = float(v)
        else:
            out[k] = v
    return out


def get_result(
    model: PredictiveModel, store: SessionStore, session_id: str, args: dict[str, Any]
) -> dict[str, Any]:
    del model  # reads stored results only
    result_id = args["result_id"]
    try:
        stored = store.load_result(session_id, result_id)
        table = pd.read_csv(
            store.result_csv_path(session_id, result_id),
            dtype=str,
            keep_default_na=False,
            na_filter=False,
        )
    except StoreError as exc:
        raise ToolError(exc.code, exc.message) from None

    limit = args.get("limit", GET_RESULT_DEFAULT_LIMIT)
    if not 1 <= limit <= GET_RESULT_MAX_LIMIT:
        raise ToolError("invalid_limit", f"limit must be between 1 and {GET_RESULT_MAX_LIMIT}.")
    mask = pd.Series(True, index=table.index)
    applied: dict[str, Any] = {}
    if args.get("predicted_class") is not None:
        if "predicted_class" not in table:
            raise ToolError("invalid_filter", "This result has no predicted_class column.")
        mask &= table["predicted_class"] == args["predicted_class"]
        applied["predicted_class"] = args["predicted_class"]
    if args.get("outcome") is not None:
        if "outcome" not in table:
            raise ToolError(
                "invalid_filter",
                "Outcome filters need an evaluation result (from evaluate_labeled).",
            )
        code = {v: k for k, v in metrics.OUTCOME_NAMES.items()}[args["outcome"]]
        mask &= table["outcome"] == code
        applied["outcome"] = args["outcome"]
    if args.get("status") is not None:
        if "status" not in table:
            raise ToolError("invalid_filter", "This result has no per-row status.")
        mask &= table["status"] == args["status"]
        applied["status"] = args["status"]
    if args.get("row_numbers") is not None:
        wanted = {str(n) for n in args["row_numbers"]}
        if "row" not in table:
            raise ToolError("invalid_filter", "This result has no row numbers.")
        mask &= table["row"].isin(wanted)
        applied["row_numbers"] = args["row_numbers"][:GET_RESULT_MAX_LIMIT]

    matches = table[mask]
    rows = [_typed(r) for r in matches.head(limit).to_dict("records")]
    payload: dict[str, Any] = {
        "tool": "get_result",
        "result_id": result_id,
        "kind": stored.get("kind"),
        "filters": applied,
        "total_matches": len(matches),
        "returned": len(rows),
        "summary": stored.get("summary", {}),
        "rows": rows,
    }
    while len(rows) > 1 and len(json.dumps(payload)) > GET_RESULT_MAX_BYTES:
        rows.pop()
        payload["returned"] = len(rows)
        payload["truncated_to_fit"] = True
    if stored.get("kind") == "evaluation":
        payload["outcome_codes"] = metrics.OUTCOME_NAMES
    return payload
