"""The hand-written agent loop: model <-> tools, with limits, failure handling and an
activity record.

One call to :meth:`Agent.run_turn` handles one user message:

1. load the session history (trimmed if long, see ``history.py``) and append the user turn:
   a code-generated context block (file ids and summaries, example names) plus the text;
2. call the model; if it asks for tools, run every requested call (parallel calls are run
   in order and all results go back in ONE user message), append, and call the model again;
3. stop when the model stops asking for tools, or on a limit or failure.

Each model response is one *step*; every activity entry records its ``model_step``, the
1-based index of the model response (model call) within the turn that asked for the call.

Separate step for conditional tasks: if one model response asks for ``evaluate_labeled``
together with ``predict_record`` or ``predict_batch``, the evaluation runs and the
prediction call(s) are not run. Each gets the coded error ``same_step_as_evaluation``,
telling the model to read the evaluation first and, if the user's condition is met (or
there was none), to request the prediction in its next step. A refused call is recorded
in the activity with status ``refused``; it does not count towards the tool-call limit and
it does not make the turn a ``tool_error``, because nothing failed: the app held the call
back on purpose and the model can recover in the same turn. If no prediction call follows
later in the turn, a code-written notice says that the held-back prediction was not run.

Status precedence: ``capped`` / ``model_error`` > ``tool_error`` > ``limit_reached`` > ``ok``.
Notices are written by code, never by the model, so a failed tool call is always visible.
The history saved at the end is always valid for the next request: every ``tool_use`` has
its ``tool_result``, and a turn that ends without a model reply gets a short app-written
assistant note saying so.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from goodware.tools.registry import ToolDispatcher, tool_definitions
from goodware.tools.store import SessionStore, StoreError, UploadInfo

from .chat_model import ChatModel, ChatModelError, ChatResponse
from .history import trim_history
from .limits import DailyCallCounter
from .prompt import SYSTEM_PROMPT, context_block

log = logging.getLogger(__name__)

MAX_PAUSE_RESUMES = 3
_NO_RESULT_SUFFIX = re.compile(r"\s*No result was produced\.?\s*$", re.IGNORECASE)
ARG_TEXT_LIMIT = 80
KEY_FIELDS = {
    "predict_record": ["source", "sha1", "predicted_class", "malware_score", "threshold"],
    "predict_batch": ["file_id", "counts"],
    "evaluate_labeled": [
        "file_id", "samples", "accuracy", "auc", "auc_undefined_reason", "min_accuracy",
        "meets_min_accuracy", "tn", "fp", "fn", "tp",
    ],
    "get_result": ["filters", "total_matches", "returned"],
}  # fmt: skip
PREDICTION_TOOLS = frozenset({"predict_record", "predict_batch"})
SAME_STEP_CODE = "same_step_as_evaluation"
SAME_STEP_MESSAGE = (
    "Not run: this prediction was requested in the same step as evaluate_labeled. Read the "
    "evaluation result first; if the user's condition is met (or the user gave no condition), "
    "request the prediction in your next step."
)


@dataclass
class AgentConfig:
    max_tool_calls_per_turn: int = 8
    daily_model_call_cap: int = 400
    turn_timeout_seconds: float = 120.0
    max_history_messages: int = 60


@dataclass
class ActivityEntry:
    seq: int
    tool: str
    arguments: Any
    status: str  # ok | error | skipped | refused
    duration_ms: int
    model_step: int = 0  # 1-based index of the model response that asked for this call
    result_id: str | None = None
    key_results: dict[str, Any] | None = None
    error: dict[str, str] | None = None


@dataclass
class TurnResult:
    turn_id: str
    reply: str
    status: str  # ok | tool_error | limit_reached | model_error | capped
    activity: list[ActivityEntry]
    result_ids: list[str]
    results: list[dict[str, Any]]  # successful tool payloads: {"tool", "result_id", "result"}
    notices: list[str]
    model_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def truncate_args(value: Any, limit: int = ARG_TEXT_LIMIT) -> Any:
    """Copy of tool arguments with long strings shortened, for the activity record."""
    if isinstance(value, str):
        return value if len(value) <= limit else f"{value[:limit]}… (+{len(value) - limit} chars)"
    if isinstance(value, dict):
        return {k: truncate_args(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        items = [truncate_args(v, limit) for v in value[:20]]
        return items + ([f"… (+{len(value) - 20} items)"] if len(value) > 20 else [])
    return value


@dataclass
class _TurnState:
    messages: list[dict[str, Any]]
    activity: list[ActivityEntry] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    failures: list[ActivityEntry] = field(default_factory=list)
    skipped: int = 0
    refused: int = 0
    predicted_after_refusal: bool = False
    tool_calls: int = 0
    model_calls: int = 0
    limit_hit: bool = False
    model_error: str | None = None
    capped: bool = False
    extra_notices: list[str] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        chat_model: ChatModel,
        dispatcher: ToolDispatcher,
        store: SessionStore,
        *,
        config: AgentConfig | None = None,
        counter: DailyCallCounter | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.chat_model = chat_model
        self.dispatcher = dispatcher
        self.store = store
        self.config = config or AgentConfig()
        self.counter = counter or DailyCallCounter(
            store.base_dir / "usage.json", self.config.daily_model_call_cap
        )
        self.system_prompt = system_prompt
        self.tools = tool_definitions()
        self.clock = clock

    # --- public -----------------------------------------------------------------------

    def run_turn(
        self, session_id: str, user_text: str, attachments: list[str] | None = None
    ) -> TurnResult:
        """Handle one user message. ``attachments`` are file ids uploaded with it."""
        with self.store.session_lock(session_id):
            return self._run_turn(session_id, user_text, attachments or [])

    # --- internals ----------------------------------------------------------------------

    def _user_message(self, session_id: str, user_text: str, attachments: list[str]):
        attached: list[UploadInfo] = []
        missing: list[str] = []
        for fid in attachments:
            try:
                attached.append(self.store.upload_info(session_id, fid))
            except StoreError:
                missing.append(str(fid)[:40])
        attached_ids = {u.file_id for u in attached}
        others = [u for u in self.store.list_uploads(session_id) if u.file_id not in attached_ids]
        context = context_block(attached, others, self.dispatcher.examples(), missing)
        text = user_text.strip() or "(no message text)"
        message = {
            "role": "user",
            "content": [{"type": "text", "text": context}, {"type": "text", "text": text}],
        }
        return message, missing

    def _run_turn(self, session_id: str, user_text: str, attachments: list[str]) -> TurnResult:
        turn_id = uuid.uuid4().hex[:12]
        started = self.clock()
        deadline = started + self.config.turn_timeout_seconds
        history = trim_history(
            self.store.load_history(session_id), self.config.max_history_messages
        )
        user_message, missing = self._user_message(session_id, user_text, attachments)
        state = _TurnState(messages=[*history, user_message])
        if missing:
            state.extra_notices.append(f"Attachment(s) not found in this session: {missing}.")

        reply = self._loop(session_id, state, deadline)
        if state.messages[-1]["role"] == "user":
            # No model reply ended the turn: record that, so the history stays well-formed.
            note = "(Application note: this request ended without an answer from the AI model.)"
            state.messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": note}]}
            )
        self.store.save_history(session_id, state.messages)

        result = self._result(turn_id, reply, state)
        self.store.append_activity(
            session_id,
            {
                "turn_id": turn_id,
                "time": time.time(),
                "status": result.status,
                "model_calls": state.model_calls,
                "tool_calls": [asdict(a) for a in state.activity],
                "notices": result.notices,
            },
        )
        log.info(
            "agent_turn %s",
            json.dumps(
                {
                    "turn_id": turn_id,
                    "status": result.status,
                    "model_calls": state.model_calls,
                    "tool_calls": state.tool_calls,
                    "tools": [a.tool for a in state.activity],
                    "duration_ms": int((self.clock() - started) * 1000),
                }
            ),
        )
        return result

    def _call_model(self, state: _TurnState, deadline: float, tool_choice=None):
        if self.clock() > deadline:
            state.model_error = "The request took too long and was stopped (turn time limit)."
            return None
        if not self.counter.try_acquire():
            state.capped = True
            return None
        state.model_calls += 1
        try:
            return self.chat_model.create(
                system=self.system_prompt,
                tools=self.tools,
                messages=state.messages,
                tool_choice=tool_choice,
            )
        except ChatModelError as exc:
            state.model_error = exc.user_message
        except Exception:
            log.exception("model_call raised an unexpected error")
            state.model_error = "The AI model call failed unexpectedly."
        return None

    def _loop(self, session_id: str, state: _TurnState, deadline: float) -> str:
        pauses = 0
        while True:
            tool_choice = {"type": "none"} if state.limit_hit else None
            response: ChatResponse | None = self._call_model(state, deadline, tool_choice)
            if response is None:
                return ""
            stop = response.stop_reason
            tool_uses = response.tool_uses()

            if stop == "refusal":
                category = (response.stop_details or {}).get("category")
                state.model_error = "The AI model declined to answer this request" + (
                    f" (category: {category})." if category else "."
                )
                return ""  # the refused output is not added to the history
            if stop == "max_tokens" and tool_uses:
                state.model_error = "The AI model's response was cut off before a tool call."
                return ""  # a truncated tool call is never run or stored
            if stop == "pause_turn":
                state.messages.append({"role": "assistant", "content": response.content})
                pauses += 1
                if pauses > MAX_PAUSE_RESUMES:
                    state.model_error = "The AI model paused too many times."
                    return ""
                continue

            state.messages.append({"role": "assistant", "content": response.content})
            if stop != "tool_use" or not tool_uses:
                if stop == "max_tokens":
                    state.extra_notices.append("The reply was cut off at the length limit.")
                return response.text()
            if state.limit_hit:
                # Tools were disabled for this call; the model should not ask again.
                state.messages.append(
                    {"role": "user", "content": self._skip_results(state, tool_uses)}
                )
                return ""
            state.messages.append(
                {"role": "user", "content": self._run_tools(session_id, state, tool_uses)}
            )

    def _skip_results(self, state: _TurnState, tool_uses: list[dict]) -> list[dict]:
        out = []
        for tu in tool_uses:
            state.skipped += 1
            state.activity.append(
                ActivityEntry(
                    seq=len(state.activity) + 1,
                    tool=tu["name"],
                    arguments=truncate_args(tu.get("input")),
                    status="skipped",
                    duration_ms=0,
                    model_step=state.model_calls,
                    error={"code": "tool_call_limit", "message": "Not run: tool-call limit."},
                )
            )
            body = {
                "ok": False,
                "error": {
                    "code": "tool_call_limit",
                    "message": f"Not run: the limit of {self.config.max_tool_calls_per_turn} "
                    "tool calls per message was reached. Report what you have so far.",
                },
            }
            out.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": json.dumps(body),
                    "is_error": True,
                }
            )
        return out

    def _refuse(self, state: _TurnState, tu: dict) -> dict:
        """Hold back a prediction asked for in the same step as evaluate_labeled."""
        state.refused += 1
        error = {"code": SAME_STEP_CODE, "message": SAME_STEP_MESSAGE}
        state.activity.append(
            ActivityEntry(
                seq=len(state.activity) + 1,
                tool=tu["name"],
                arguments=truncate_args(tu.get("input")),
                status="refused",
                duration_ms=0,
                model_step=state.model_calls,
                error=error,
            )
        )
        return {
            "type": "tool_result",
            "tool_use_id": tu["id"],
            "content": json.dumps({"ok": False, "error": error}),
            "is_error": True,
        }

    def _run_tools(self, session_id: str, state: _TurnState, tool_uses: list[dict]) -> list[dict]:
        results = []
        with_evaluation = any(tu["name"] == "evaluate_labeled" for tu in tool_uses)
        for tu in tool_uses:
            if with_evaluation and tu["name"] in PREDICTION_TOOLS:
                results.append(self._refuse(state, tu))
                continue
            if state.refused and tu["name"] in PREDICTION_TOOLS:
                state.predicted_after_refusal = True
            if state.tool_calls >= self.config.max_tool_calls_per_turn:
                state.limit_hit = True
                results.extend(self._skip_results(state, [tu]))
                continue
            state.tool_calls += 1
            outcome = self.dispatcher.dispatch(session_id, tu["name"], tu.get("input"))
            entry = ActivityEntry(
                seq=len(state.activity) + 1,
                tool=tu["name"],
                arguments=truncate_args(tu.get("input")),
                status="ok" if outcome.ok else "error",
                duration_ms=outcome.duration_ms,
                model_step=state.model_calls,
                result_id=outcome.result_id,
                key_results=(
                    {
                        k: outcome.result[k]
                        for k in KEY_FIELDS.get(tu["name"], [])
                        if k in outcome.result
                    }
                    if outcome.ok
                    else None
                ),
                error=outcome.error,
            )
            state.activity.append(entry)
            if outcome.ok:
                state.results.append(
                    {"tool": tu["name"], "result_id": outcome.result_id, "result": outcome.result}
                )
            else:
                state.failures.append(entry)
            block = {
                "type": "tool_result",
                "tool_use_id": tu["id"],
                "content": json.dumps(outcome.result),
            }
            if not outcome.ok:
                block["is_error"] = True
            results.append(block)
        return results

    def _result(self, turn_id: str, reply: str, state: _TurnState) -> TurnResult:
        notices: list[str] = []
        if state.failures:
            details = "; ".join(
                f"{f.tool} ({f.error['code']}: {_failure_reason(f.error['message'])})"
                for f in state.failures
                if f.error
            )
            n = len(state.failures)
            notices.append(
                f"{n} tool call{'s' if n > 1 else ''} failed: {details}. "
                "No result was produced for "
                f"{'these calls' if n > 1 else 'this call'}."
            )
        if state.skipped:
            notices.append(
                f"Stopped after {self.config.max_tool_calls_per_turn} tool calls (the per-message "
                f"limit); {state.skipped} requested call(s) were not run."
            )
        if state.refused and not state.predicted_after_refusal:
            notices.append(
                "A prediction requested in the same step as evaluate_labeled was not run "
                "(predictions must wait for the evaluation result), and it was not requested "
                "again in a later step."
            )
        if state.capped:
            notices.append(
                f"The app's daily limit of {self.counter.cap} AI model calls has been reached. "
                "Please try again after midnight UTC."
            )
        if state.model_error:
            notices.append(f"AI model error: {state.model_error}")
        notices.extend(state.extra_notices)

        if state.capped:
            status = "capped"
        elif state.model_error:
            status = "model_error"
        elif state.failures:
            status = "tool_error"
        elif state.skipped:
            status = "limit_reached"
        else:
            status = "ok"

        if not reply:
            if state.capped:
                reply = "The AI model's daily usage limit has been reached, so I can't answer now."
            elif state.model_error:
                reply = (
                    f"Sorry, this request could not be completed: {state.model_error} "
                    "Any tool results listed in the activity record are still valid. "
                    "Please try again."
                )
            elif state.skipped:
                reply = "I stopped because the tool-call limit for one message was reached."
            else:
                reply = "(The AI model returned no text.)"

        result_ids: list[str] = []
        for r in state.results:
            if r["result_id"] and r["result_id"] not in result_ids:
                result_ids.append(r["result_id"])
        return TurnResult(
            turn_id=turn_id,
            reply=reply,
            status=status,
            activity=state.activity,
            result_ids=result_ids,
            results=state.results,
            notices=notices,
            model_calls=state.model_calls,
        )


def _failure_reason(message: object) -> str:
    """A tool error message without a trailing full stop or "No result was produced." (the
    notice says that once, for all failed calls)."""
    return _NO_RESULT_SUFFIX.sub("", str(message)).rstrip(" .") or "no details"
