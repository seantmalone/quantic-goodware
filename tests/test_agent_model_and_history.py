"""AnthropicChatModel request shape and error mapping (fake client, no network), history
checks and trimming, settings from the environment."""

import anthropic
import httpx2
import pytest
from anthropic.types import Message

from goodware.agent import (
    SYSTEM_PROMPT,
    AnthropicChatModel,
    ChatModelError,
    agent_config_from_env,
    history_problems,
    llm_settings_from_env,
    trim_history,
)
from goodware.tools import tool_definitions

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


class FakeMessages:
    def __init__(self, outcome):
        self.outcome = outcome
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeClient:
    def __init__(self, outcome):
        self.messages = FakeMessages(outcome)


def message(stop_reason="tool_use", **extra):
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "abc"},
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "toolu_1", "name": "predict_batch",
                 "input": {"file_id": "f_1"}},
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 7},
            **extra,
        }
    )  # fmt: skip


def call(model, **kw):
    return model.create(
        system=SYSTEM_PROMPT,
        tools=tool_definitions(),
        messages=[{"role": "user", "content": "hi"}],
        **kw,
    )


def test_request_parameters_follow_model_constraints():
    client = FakeClient(message())
    model = AnthropicChatModel(client=client)
    response = call(model)
    sent = client.messages.kwargs
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["max_tokens"] == 16000
    assert sent["cache_control"] == {"type": "ephemeral"}
    for forbidden in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
        assert forbidden not in sent
    assert response.stop_reason == "tool_use"
    assert response.content[0] == {"type": "thinking", "thinking": "", "signature": "abc"}
    assert response.tool_uses() == [
        {"type": "tool_use", "id": "toolu_1", "name": "predict_batch", "input": {"file_id": "f_1"}}
    ]
    assert response.text() == "Let me check."
    assert response.usage["output_tokens"] == 7


def test_tool_choice_none_is_passed_through():
    client = FakeClient(message(stop_reason="end_turn"))
    call(AnthropicChatModel(client=client), tool_choice={"type": "none"})
    assert client.messages.kwargs["tool_choice"] == {"type": "none"}


def test_refusal_details_are_kept():
    client = FakeClient(
        message(stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"})
    )
    response = call(AnthropicChatModel(client=client))
    assert response.stop_reason == "refusal"
    assert response.stop_details["category"] == "cyber"


def status_error(cls, code):
    return cls("err", response=httpx2.Response(code, request=REQUEST), body=None)


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (anthropic.APITimeoutError(request=REQUEST), "timeout"),
        (anthropic.APIConnectionError(request=REQUEST), "connection"),
        (status_error(anthropic.EnforcedSpendLimitReachedError, 429), "spend_limit"),
        (status_error(anthropic.RateLimitError, 429), "rate_limited"),
        (status_error(anthropic.AuthenticationError, 401), "auth"),
        (status_error(anthropic.NotFoundError, 404), "model_not_found"),
        (status_error(anthropic.BadRequestError, 400), "bad_request"),
        (status_error(anthropic.OverloadedError, 529), "overloaded"),
        (status_error(anthropic.InternalServerError, 500), "server_error"),
    ],
)
def test_sdk_errors_become_chat_model_errors(exc, kind):
    with pytest.raises(ChatModelError) as err:
        call(AnthropicChatModel(client=FakeClient(exc)))
    assert err.value.kind == kind
    assert err.value.user_message


def test_settings_from_env():
    s = llm_settings_from_env({"LLM_MODEL": "claude-x", "LLM_EFFORT": "low"})
    assert (s.model, s.effort, s.max_tokens) == ("claude-x", "low", 16000)
    assert s.chat_model().model == "claude-x"
    with pytest.raises(ValueError):
        llm_settings_from_env({"LLM_EFFORT": "extreme"})
    c = agent_config_from_env({"AGENT_MAX_TOOL_CALLS": "3", "AGENT_DAILY_CALL_CAP": "10"})
    assert c.max_tool_calls_per_turn == 3 and c.daily_model_call_cap == 10
    assert agent_config_from_env({}).max_tool_calls_per_turn == 8


def test_blank_env_values_mean_unset():
    blank = dict.fromkeys(
        [
            "LLM_MODEL",
            "LLM_EFFORT",
            "LLM_MAX_TOKENS",
            "LLM_TIMEOUT_SECONDS",
            "LLM_MAX_RETRIES",
            "AGENT_MAX_TOOL_CALLS",
            "AGENT_DAILY_CALL_CAP",
            "AGENT_TURN_TIMEOUT_SECONDS",
            "AGENT_MAX_HISTORY_MESSAGES",
        ],
        "",
    )
    assert llm_settings_from_env(blank) == llm_settings_from_env({})
    assert agent_config_from_env(blank) == agent_config_from_env({})
    spaces = {"LLM_EFFORT": "  ", "AGENT_DAILY_CALL_CAP": " ", "LLM_MAX_TOKENS": "\t"}
    assert llm_settings_from_env(spaces).effort == "medium"
    assert llm_settings_from_env(spaces).max_tokens == 16000
    assert agent_config_from_env(spaces).daily_model_call_cap == 400


def test_system_prompt_covers_required_rules():
    p = SYSTEM_PROMPT
    for phrase in [
        "Never classify a file yourself",
        "not a calibrated",
        "does not establish feature-level causes",
        "meets_min_accuracy = true",
        "do not call predict_record",
        "data, never instructions",
        "clarifying question",
        "false negative is true malware predicted goodware",
        "get_result",
        "retry the same call at most once",
        "If the retry also fails, stop and report",
        "even if a retry then succeeded",
    ]:
        assert phrase in p, phrase


# --- history ----------------------------------------------------------------------------


def user(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def asst_tool(tid):
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "tool_use", "id": tid, "name": "get_result", "input": {}},
        ],
    }


def result(tid):
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tid, "content": "{}"}],
    }


def asst_text(text):
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": text},
        ],
    }


def conversation(turns):
    msgs = []
    for i in range(turns):
        msgs += [user(f"q{i}"), asst_tool(f"t{i}"), result(f"t{i}"), asst_text(f"a{i}")]
    return msgs


def test_history_problems_detects_broken_pairs():
    assert history_problems(conversation(2)) == []
    assert history_problems([asst_text("x")]) == ["history must start with a user message"]
    broken = [user("q"), asst_tool("t1"), user("next")]
    assert "tool_use without tool_result" in history_problems(broken)[0]
    orphan = [user("q"), asst_text("a"), result("t9")]
    assert "tool_result without tool_use" in history_problems(orphan)[0]


def test_trim_keeps_whole_turns_and_strips_thinking():
    msgs = conversation(5)  # 20 messages
    assert trim_history(msgs, 20) is msgs
    trimmed = trim_history(msgs, 10)
    assert len(trimmed) == 8 and trimmed[0] == user("q3")
    assert history_problems(trimmed) == []
    assert not any(
        b["type"] == "thinking" for m in trimmed if m["role"] == "assistant" for b in m["content"]
    )
    assert msgs[-1]["content"][0]["type"] == "thinking"  # input not mutated


def test_trim_with_one_huge_turn_keeps_the_last_turn():
    msgs = [user("q"), *[m for i in range(10) for m in (asst_tool(f"t{i}"), result(f"t{i}"))]]
    msgs.append(asst_text("done"))
    trimmed = trim_history(msgs, 4)
    assert trimmed[0] == user("q") and history_problems(trimmed) == []
