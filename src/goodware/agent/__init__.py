"""The tool-using agent: chat-model interface, loop, limits and prompt."""

from .agent import ActivityEntry, Agent, AgentConfig, TurnResult
from .chat_model import (
    AnthropicChatModel,
    ChatModel,
    ChatModelError,
    ChatResponse,
    ScriptedChatModel,
)
from .config import LLMSettings, agent_config_from_env, llm_settings_from_env
from .history import history_problems, trim_history
from .limits import DailyCallCounter
from .prompt import SYSTEM_PROMPT

__all__ = [
    "SYSTEM_PROMPT",
    "ActivityEntry",
    "Agent",
    "AgentConfig",
    "AnthropicChatModel",
    "ChatModel",
    "ChatModelError",
    "ChatResponse",
    "DailyCallCounter",
    "LLMSettings",
    "ScriptedChatModel",
    "TurnResult",
    "agent_config_from_env",
    "history_problems",
    "llm_settings_from_env",
    "trim_history",
]
