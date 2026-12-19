"""Tool specifications (single source for names, schemas and descriptions) and the dispatcher.

``TOOL_SPECS`` drives both the Anthropic tool definitions sent to the model and the
argument validation in :class:`ToolDispatcher`, so the two cannot drift.

Strict tool use: ``predict_batch``, ``evaluate_labeled`` and ``get_result`` are declared
``strict: true`` (every object sets ``additionalProperties: false``; no numeric or string
constraints, which strict mode does not support - ranges are checked in code).
``predict_record`` is not strict: its ``record`` is a free-form object so that a record
with missing or misspelt feature names reaches the schema validator and is reported back,
instead of the model being forced to fill in all 27 fields itself.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from goodware.data.schema import CLASS_NAMES, INPUT_COLUMNS

from . import functions as fn
from .memory import heavy_call
from .metrics import OUTCOME_NAMES
from .model_api import PredictiveModel
from .store import SessionStore, StoreError

log = logging.getLogger(__name__)

ToolFunction = Callable[[PredictiveModel, SessionStore, str, dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    strict: bool

    def definition(self) -> dict[str, Any]:
        """The Anthropic ``tools`` entry."""
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if self.strict:
            d["strict"] = True
        return d


_FEATURES = ", ".join(INPUT_COLUMNS)
_CLASSES = sorted(CLASS_NAMES.values())

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="predict_record",
        description=(
            "Single Record Prediction Tool. Classify ONE PE-header record as goodware or "
            "malware with the trained production model. Call it when the user wants one "
            "record classified, or for the conditional task only after evaluate_labeled "
            "returned meets_min_accuracy = true. Give exactly one of: 'record_ref' (preferred: "
            "'example:<name>' for a built-in example, or 'file:<file_id>#<row>' for a 1-based "
            "data row of an uploaded CSV) or 'record' (an object with exactly these 27 input "
            f"names: {_FEATURES}; numbers for numeric fields, strings for text fields, text may "
            "be empty; never include Label). Pass the user's values unchanged and never invent "
            "missing values: the tool reports missing, unexpected or mistyped fields. Returns "
            "predicted_class, malware_score (model score, not calibrated confidence), "
            "threshold, model_version and result_id."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "record": {
                    "type": "object",
                    "description": "The 27 input fields of one record, exactly as given.",
                },
                "record_ref": {
                    "type": "string",
                    "description": "'example:<name>' or 'file:<file_id>#<row>' (row is 1-based).",
                },
            },
            "additionalProperties": False,
        },
        strict=False,
    ),
    ToolSpec(
        name="predict_batch",
        description=(
            "Batch Prediction Tool. Classify every row of an uploaded CSV (by file_id) with "
            "the production model. Call it when the user asks to classify a file or batch. "
            "Returns counts of malware, goodware and invalid rows, the first rows of the "
            "per-row table, result_id and a download_path for the full table. Invalid rows are "
            "kept, counted and given a reason; a Label column, if present, is ignored."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Id of an uploaded CSV, e.g. f_..."}
            },
            "required": ["file_id"],
            "additionalProperties": False,
        },
        strict=True,
    ),
    ToolSpec(
        name="evaluate_labeled",
        description=(
            "Labeled Data Evaluation Tool. Score the production model on an uploaded CSV that "
            "has true Label values (0 goodware, 1 malware). Call it when the user asks how "
            "well the model does on a labeled file, and as the FIRST step of the conditional "
            "task, passing the user's minimum accuracy. Returns sample counts, class mapping, "
            "confusion matrix (rows = true class, columns = predicted class) with tn/fp/fn/tp, "
            "accuracy, AUC (null with auc_undefined_reason when only one true class is "
            "present), result_id, and, when min_accuracy is given, meets_min_accuracy "
            "(accuracy >= minimum, computed in code)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Id of an uploaded labeled CSV."},
                "min_accuracy": {
                    "type": "number",
                    "description": (
                        "Optional minimum accuracy from the user. 0-1 is a fraction (0.98); "
                        "above 1 up to 100 is a percentage (98). Pass the user's number as given."
                    ),
                },
            },
            "required": ["file_id"],
            "additionalProperties": False,
        },
        strict=True,
    ),
    ToolSpec(
        name="get_result",
        description=(
            "Look up rows of a stored result from this session by result_id, for follow-up "
            "questions (for example: list the false negatives, show invalid rows, show rows "
            "3 and 7, which rows were predicted malware). Filters combine with AND. Returns "
            "total_matches, up to 'limit' rows (default 20, max 50) and the stored summary. "
            "Outcome filters apply to evaluation results only."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "result_id": {"type": "string", "description": "A result_id, e.g. r_..."},
                "predicted_class": {"type": "string", "enum": _CLASSES},
                "outcome": {"type": "string", "enum": sorted(OUTCOME_NAMES.values())},
                "status": {"type": "string", "enum": ["invalid", "valid"]},
                "row_numbers": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "1-based data row numbers.",
                },
                "limit": {"type": "integer", "description": "Rows to return, 1-50."},
            },
            "required": ["result_id"],
            "additionalProperties": False,
        },
        strict=True,
    ),
)

SPECS_BY_NAME: dict[str, ToolSpec] = {s.name: s for s in TOOL_SPECS}


def tool_definitions() -> list[dict[str, Any]]:
    return [s.definition() for s in TOOL_SPECS]


# --- minimal JSON-schema check for the subset used above -------------------------------


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    raise ValueError(f"unsupported schema type {expected}")


def schema_errors(value: Any, schema: dict[str, Any], path: str = "input") -> list[str]:
    """Check ``value`` against the schema subset used by TOOL_SPECS; return problems."""
    errors: list[str] = []
    expected = schema.get("type")
    if expected and not _type_ok(value, expected):
        return [f"{path} must be of type {expected}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path} must be one of {schema['enum']}"]
    if expected == "object":
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}.{name} is required")
        if schema.get("additionalProperties") is False:
            extra = [k for k in value if k not in props]
            if extra:
                errors.append(f"{path} has unknown argument(s) {extra[:5]}")
        for name, sub in props.items():
            if name in value:
                errors.extend(schema_errors(value[name], sub, f"{path}.{name}"))
    if expected == "array" and "items" in schema:
        for i, item in enumerate(value[:100]):
            errors.extend(schema_errors(item, schema["items"], f"{path}[{i}]"))
            if errors:
                break
    return errors


# --- dispatcher ------------------------------------------------------------------------


@dataclass
class ToolOutcome:
    """What one dispatched call produced. ``result`` is what the model sees."""

    name: str
    ok: bool
    result: dict[str, Any]
    duration_ms: int
    error: dict[str, str] | None = None
    result_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


class ToolDispatcher:
    """Validates arguments, runs a tool and never raises: failures become error results."""

    def __init__(
        self,
        model: PredictiveModel,
        store: SessionStore,
        *,
        examples_dir: str | os.PathLike[str] | None = None,
    ):
        self.model = model
        self.store = store
        self.examples_dir = examples_dir
        self._functions: dict[str, ToolFunction] = {
            "predict_record": lambda m, s, sid, a: fn.predict_record(
                m, s, sid, a, examples_dir=self.examples_dir
            ),
            "predict_batch": fn.predict_batch,
            "evaluate_labeled": fn.evaluate_labeled,
            "get_result": fn.get_result,
        }
        assert set(self._functions) == set(SPECS_BY_NAME)

    def examples(self) -> list[str]:
        return fn.list_examples(self.examples_dir)

    def dispatch(self, session_id: str, name: str, raw_input: Any) -> ToolOutcome:
        start = time.perf_counter()
        result = self._run(session_id, name, raw_input)
        duration_ms = int((time.perf_counter() - start) * 1000)
        ok = bool(result.get("ok"))
        outcome = ToolOutcome(
            name=name,
            ok=ok,
            result=result,
            duration_ms=duration_ms,
            error=None if ok else result["error"],
            result_id=result.get("result_id") if ok else None,
        )
        log.info(
            "tool_call %s",
            json.dumps(
                {
                    "tool": name,
                    "ok": ok,
                    "error_code": None if ok else result["error"]["code"],
                    "result_id": outcome.result_id,
                    "duration_ms": duration_ms,
                }
            ),
        )
        return outcome

    def _run(self, session_id: str, name: str, raw_input: Any) -> dict[str, Any]:
        try:
            fault = self.store.consume_fail_next_tool(session_id)
        except StoreError as exc:
            return _error(exc.code, exc.message)
        if fault:
            log.warning("tool_call %s failed: injected fault", name)
            return _error(
                "tool_failure",
                "Internal tool failure (a fault was injected for testing). No result was produced.",
            )
        spec = SPECS_BY_NAME.get(name)
        if spec is None:
            return _error("unknown_tool", f"There is no tool named {str(name)[:60]!r}.")
        args = raw_input
        if isinstance(raw_input, str | bytes):
            try:
                args = json.loads(raw_input)
            except ValueError:
                return _error("invalid_arguments", "Tool input is not valid JSON.")
        problems = schema_errors(args, spec.input_schema)
        if problems:
            return _error("invalid_arguments", "; ".join(problems[:5]))
        try:
            # One tool call at a time per process: a near-limit file parse plus inference
            # peaks at ~100 MB, so concurrent calls must not stack (see tools/memory.py).
            with heavy_call():
                payload = self._functions[name](self.model, self.store, session_id, args)
        except fn.ToolError as exc:
            return _error(exc.code, exc.message)
        except StoreError as exc:
            return _error(exc.code, exc.message)
        except Exception:
            log.exception("tool_call %s raised", name)
            return _error(
                "tool_failure", "Internal error while running the tool. No result was produced."
            )
        return {"ok": True, **payload}
