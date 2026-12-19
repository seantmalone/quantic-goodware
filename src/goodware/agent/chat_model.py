"""The AI-model side of the agent: a small interface, the Anthropic implementation and a
scripted implementation for deterministic tests.

Content blocks travel as plain dicts in the Messages API shape (``{"type": "text", ...}``,
``{"type": "tool_use", "id", "name", "input"}``, ``{"type": "thinking", ...}``) so the
history can be stored as JSON and sent back unchanged.
"""

from __future__ import annotations

import copy
import itertools
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TOKENS = 16000
DEFAULT_TIMEOUT_SECONDS = 45.0
DEFAULT_MAX_RETRIES = 1


@dataclass
class ChatResponse:
    content: list[dict[str, Any]]
    stop_reason: str | None
    stop_details: dict[str, Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None

    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]

    def text(self) -> str:
        return "\n\n".join(
            b["text"] for b in self.content if b.get("type") == "text" and b.get("text")
        ).strip()


class ChatModelError(Exception):
    """A model call failed. ``kind`` is machine-readable; ``user_message`` is safe to show."""

    def __init__(self, kind: str, user_message: str, *, detail: str = ""):
        self.kind = kind
        self.user_message = user_message
        self.detail = detail
        super().__init__(f"{kind}: {user_message}")


class ChatModel(Protocol):
    def create(
        self,
        *,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tool_choice: dict[str, Any] | None = None,
    ) -> ChatResponse: ...


# --- Anthropic ----------------------------------------------------------------------


def _classify(exc: Exception) -> ChatModelError:
    """Map SDK exceptions (most specific first) to a ChatModelError."""
    import anthropic

    checks: list[tuple[type[BaseException], str, str]] = [
        (anthropic.APITimeoutError, "timeout", "The AI model did not respond in time."),
        (anthropic.APIConnectionError, "connection", "The AI service could not be reached."),
        (
            anthropic.EnforcedSpendLimitReachedError,
            "spend_limit",
            "The AI service spending limit has been reached.",
        ),
        (anthropic.RateLimitError, "rate_limited", "The AI service is rate limiting requests."),
        (anthropic.AuthenticationError, "auth", "The AI service rejected the server credentials."),
        (anthropic.PermissionDeniedError, "permission", "The AI service refused this request."),
        (anthropic.NotFoundError, "model_not_found", "The configured AI model is not available."),
        (anthropic.ContentTooLargeError, "too_large", "The request to the AI model was too large."),
        (anthropic.BadRequestError, "bad_request", "The AI service rejected the request."),
        (anthropic.OverloadedError, "overloaded", "The AI service is overloaded."),
        (anthropic.GatewayTimeoutError, "timeout", "The AI model did not respond in time."),
        (anthropic.InternalServerError, "server_error", "The AI service had an internal error."),
        (anthropic.APIStatusError, "api_error", "The AI service returned an error."),
    ]
    for cls, kind, message in checks:
        if isinstance(exc, cls):
            return ChatModelError(kind, message, detail=type(exc).__name__)
    return ChatModelError("api_error", "The AI service call failed.", detail=type(exc).__name__)


def _to_dict(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        return obj.to_dict(mode="json")
    return dict(obj)


class AnthropicChatModel:
    """Calls the Messages API with the settings Claude Sonnet 5.5 requires.

    Request: ``model``, ``max_tokens``, ``system``, ``tools``, ``messages``,
    ``output_config={"effort": effort}``, top-level ``cache_control`` (automatic prompt
    caching), and ``tool_choice`` only when the caller passes one (``{"type": "none"}`` for
    the wrap-up call after the tool limit). No ``temperature``/``top_p``/``top_k``; no
    ``thinking`` parameter, so adaptive thinking (the default) stays on; no forced
    ``tool_choice``. Response blocks are converted with ``to_dict()`` (exactly the fields
    the API returned) so thinking blocks go back unchanged.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = DEFAULT_EFFORT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        client: Any = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            # Credentials come from the environment (ANTHROPIC_API_KEY); never passed here.
            self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=self.max_retries)
        return self._client

    def request_params(
        self,
        *,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tool_choice: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "tools": tools,
            "messages": messages,
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        return params

    def create(
        self,
        *,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tool_choice: dict[str, Any] | None = None,
    ) -> ChatResponse:
        import anthropic

        params = self.request_params(
            system=system, tools=tools, messages=messages, tool_choice=tool_choice
        )
        try:
            msg = self.client.messages.create(**params)
        except anthropic.AnthropicError as exc:
            err = _classify(exc)
            log.warning(
                "model_call failed kind=%s exc=%s status=%s request_id=%s",
                err.kind,
                type(exc).__name__,
                getattr(exc, "status_code", None),
                getattr(exc, "request_id", None),
            )
            raise err from exc
        response = ChatResponse(
            content=[b.to_dict(mode="json") for b in msg.content],
            stop_reason=msg.stop_reason,
            stop_details=_to_dict(getattr(msg, "stop_details", None)),
            usage=_to_dict(msg.usage) or {},
            request_id=getattr(msg, "_request_id", None),
        )
        log.info(
            "model_call ok stop_reason=%s input_tokens=%s output_tokens=%s request_id=%s",
            response.stop_reason,
            response.usage.get("input_tokens"),
            response.usage.get("output_tokens"),
            response.request_id,
        )
        return response


# --- scripted (tests) ---------------------------------------------------------------

ScriptItem = ChatResponse | Exception | Callable[[list[dict[str, Any]]], ChatResponse]
_ids = itertools.count(1)


def thinking_block() -> dict[str, Any]:
    """An opaque thinking block like the API returns with display omitted."""
    return {"type": "thinking", "thinking": "", "signature": f"sig-{next(_ids)}"}


def text_reply(text: str, *, stop_reason: str = "end_turn") -> ChatResponse:
    return ChatResponse(
        content=[thinking_block(), {"type": "text", "text": text}], stop_reason=stop_reason
    )


def tool_calls(*calls: tuple[str, Any], text: str | None = None) -> ChatResponse:
    """A response asking for one or more tool calls (parallel when more than one)."""
    content: list[dict[str, Any]] = [thinking_block()]
    if text:
        content.append({"type": "text", "text": text})
    for name, tool_input in calls:
        content.append(
            {"type": "tool_use", "id": f"toolu_s{next(_ids)}", "name": name, "input": tool_input}
        )
    return ChatResponse(content=content, stop_reason="tool_use")


def last_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decoded tool results from the newest user message (for callable script steps)."""
    import json

    last = messages[-1]
    return [
        json.loads(b["content"])
        for b in last["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    ]


class ScriptedChatModel:
    """Returns queued responses in order and records every request it receives.

    A queued item may be a ChatResponse, an Exception to raise, or a callable that gets the
    message history and returns a ChatResponse (to react to earlier tool results).
    """

    def __init__(self, script: Iterable[ScriptItem] = ()):
        self.script: list[ScriptItem] = list(script)
        self.calls: list[dict[str, Any]] = []

    def add(self, *items: ScriptItem) -> None:
        self.script.extend(items)

    def create(
        self,
        *,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tool_choice: dict[str, Any] | None = None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "system": system,
                "tools": copy.deepcopy(tools),
                "messages": copy.deepcopy(messages),
                "tool_choice": tool_choice,
            }
        )
        if not self.script:
            raise AssertionError("ScriptedChatModel ran out of scripted responses")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(copy.deepcopy(messages))
        return copy.deepcopy(item)
