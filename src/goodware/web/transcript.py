"""The display transcript of a session: what the chat page shows, one JSON line per turn.

``history.json`` (owned by the agent) is the conversation sent to the AI model; it can be
trimmed and holds code-generated context blocks. The page needs something else: the user's
own text and attachments, and the complete turn result (reply, status, notices, activity,
structured tool results) so that the thread, activity record and result cards can be
rebuilt exactly after a reload. That is kept here, beside the agent's files, in the same
session directory, so it expires with the session.
"""

from __future__ import annotations

import json
import time
from typing import Any

from goodware.tools import SessionStore

FILENAME = "transcript.jsonl"
MAX_TURNS_SHOWN = 60


def append_turn(
    store: SessionStore,
    session_id: str,
    *,
    user_text: str,
    attachments: list[dict[str, Any]],
    turn: dict[str, Any],
) -> dict[str, Any]:
    entry = {
        "time": time.time(),
        "user": {"text": user_text, "attachments": attachments},
        "turn": turn,
    }
    path = store.session_dir(session_id) / FILENAME
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def load_turns(store: SessionStore, session_id: str, *, last: int = MAX_TURNS_SHOWN) -> list[dict]:
    path = store.session_dir(session_id) / FILENAME
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines()[-last:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a torn line from a crash is skipped, not fatal
    return out
