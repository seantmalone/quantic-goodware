"""Settings read from environment variables (defaults in parentheses).

- ``LLM_MODEL`` (claude-sonnet-5-5), ``LLM_EFFORT`` (medium), ``LLM_MAX_TOKENS`` (16000),
  ``LLM_TIMEOUT_SECONDS`` (45, per API request), ``LLM_MAX_RETRIES`` (1, SDK retries)
- ``AGENT_MAX_TOOL_CALLS`` (8 per user message), ``AGENT_DAILY_CALL_CAP`` (400 model calls
  per UTC day, app-wide), ``AGENT_TURN_TIMEOUT_SECONDS`` (120, checked before each model
  call), ``AGENT_MAX_HISTORY_MESSAGES`` (60)
- ``ANTHROPIC_API_KEY`` is read by the SDK itself and never handled here.

A variable set to an empty or blank string counts as unset (its default applies).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from .agent import AgentConfig
from .chat_model import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    AnthropicChatModel,
)

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class LLMSettings:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES

    def chat_model(self) -> AnthropicChatModel:
        return AnthropicChatModel(
            self.model,
            effort=self.effort,
            max_tokens=self.max_tokens,
            timeout=self.timeout_seconds,
            max_retries=self.max_retries,
        )


def _get(env: Mapping[str, str], name: str, default):
    """The variable's value, or ``default`` when it is unset or blank (``FOO=""``)."""
    value = env.get(name, "").strip()
    return value if value else default


def llm_settings_from_env(env: Mapping[str, str] = os.environ) -> LLMSettings:
    effort = _get(env, "LLM_EFFORT", DEFAULT_EFFORT)
    if effort not in EFFORT_LEVELS:
        raise ValueError(f"LLM_EFFORT must be one of {EFFORT_LEVELS}")
    return LLMSettings(
        model=_get(env, "LLM_MODEL", DEFAULT_MODEL),
        effort=effort,
        max_tokens=int(_get(env, "LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
        timeout_seconds=float(_get(env, "LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
        max_retries=int(_get(env, "LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES)),
    )


def agent_config_from_env(env: Mapping[str, str] = os.environ) -> AgentConfig:
    d = AgentConfig()
    return AgentConfig(
        max_tool_calls_per_turn=int(_get(env, "AGENT_MAX_TOOL_CALLS", d.max_tool_calls_per_turn)),
        daily_model_call_cap=int(_get(env, "AGENT_DAILY_CALL_CAP", d.daily_model_call_cap)),
        turn_timeout_seconds=float(_get(env, "AGENT_TURN_TIMEOUT_SECONDS", d.turn_timeout_seconds)),
        max_history_messages=int(_get(env, "AGENT_MAX_HISTORY_MESSAGES", d.max_history_messages)),
    )
