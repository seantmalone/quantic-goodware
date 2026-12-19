"""Conversation-history checks and trimming.

The history is append-only during normal use: assistant turns are stored exactly as the
API returned them (thinking blocks included) and tool results are already bounded, so
nothing is rewritten. Only when a session's history grows past ``max_messages`` is it
trimmed, and then:

1. whole turns are dropped from the front - the cut is always at a user message that
   starts a turn (one without ``tool_result`` blocks), so every ``tool_use`` keeps its
   ``tool_result`` and the history still starts with a user message;
2. every thinking block in the kept history is removed, because thinking blocks are bound
   to the exact earlier context; once the front is cut they would no longer match. The
   API docs name removing all thinking blocks as the valid way to continue after an edit;
   text and tool calls stay.
"""

from __future__ import annotations

from typing import Any

THINKING_TYPES = {"thinking", "redacted_thinking"}


def _blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content or [])


def is_turn_start(message: dict[str, Any]) -> bool:
    return message.get("role") == "user" and not any(
        b.get("type") == "tool_result" for b in _blocks(message)
    )


def history_problems(messages: list[dict[str, Any]]) -> list[str]:
    """Structural problems that would make the API reject the history (empty = valid)."""
    problems: list[str] = []
    if messages and messages[0].get("role") != "user":
        problems.append("history must start with a user message")
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role not in ("user", "assistant"):
            problems.append(f"message {i}: unknown role {role!r}")
            continue
        blocks = _blocks(msg)
        if not blocks:
            problems.append(f"message {i}: empty content")
        if role == "assistant":
            ids = [b["id"] for b in blocks if b.get("type") == "tool_use"]
            if ids:
                nxt = messages[i + 1] if i + 1 < len(messages) else None
                answered = (
                    {b.get("tool_use_id") for b in _blocks(nxt) if b.get("type") == "tool_result"}
                    if nxt and nxt.get("role") == "user"
                    else set()
                )
                missing = [t for t in ids if t not in answered]
                if missing:
                    problems.append(f"message {i}: tool_use without tool_result: {missing}")
        else:
            results = [b.get("tool_use_id") for b in blocks if b.get("type") == "tool_result"]
            if results:
                prev = messages[i - 1] if i > 0 else None
                asked = (
                    {b.get("id") for b in _blocks(prev) if b.get("type") == "tool_use"}
                    if prev and prev.get("role") == "assistant"
                    else set()
                )
                orphans = [r for r in results if r not in asked]
                if orphans:
                    problems.append(f"message {i}: tool_result without tool_use: {orphans}")
    return problems


def trim_history(messages: list[dict[str, Any]], max_messages: int) -> list[dict[str, Any]]:
    """Return the history unchanged, or trimmed as described in the module docstring."""
    if len(messages) <= max_messages:
        return messages
    starts = [i for i, m in enumerate(messages) if is_turn_start(m)]
    cut = next((i for i in starts if len(messages) - i <= max_messages), None)
    if cut is None:
        cut = starts[-1] if starts else 0
    kept = []
    for msg in messages[cut:]:
        if msg.get("role") == "assistant":
            blocks = [b for b in _blocks(msg) if b.get("type") not in THINKING_TYPES]
            if not blocks:
                continue
            msg = {**msg, "content": blocks}
        kept.append(msg)
    return kept
