from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.llm.client import FALLBACK_BETA, AnthropicLLM
from app.llm.errors import LLMUnavailableError


def _llm(**overrides) -> AnthropicLLM:
    return AnthropicLLM(Settings(anthropic_api_key="test-key", **overrides))


async def test_request_shape_with_fallback():
    llm = _llm()
    llm.client.beta.messages.create = AsyncMock(return_value="resp")
    out = await llm.create(
        messages=[{"role": "user", "content": "q"}],
        tools=[{"name": "t"}],
        output_schema={"type": "object"},
    )
    assert out == "resp"
    kwargs = llm.client.beta.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["betas"] == [FALLBACK_BETA]
    assert kwargs["fallbacks"] == "default"
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert "thinking" not in kwargs  # always on for Opus 5.5; effort controls depth
    assert "tool_choice" not in kwargs


async def test_missing_credentials_become_503():
    llm = _llm()
    llm.client.beta.messages.create = AsyncMock(
        side_effect=TypeError('"Could not resolve authentication method. Expected one of api_key')
    )
    with pytest.raises(LLMUnavailableError):
        await llm.create(messages=[], tools=[], output_schema={})


async def test_request_without_fallback_and_tools_disabled():
    llm = _llm(llm_refusal_fallback=False, llm_effort="low")
    llm.client.messages.create = AsyncMock(return_value="resp")
    await llm.create(messages=[], tools=[], output_schema={}, allow_tools=False)
    kwargs = llm.client.messages.create.call_args.kwargs
    assert kwargs["tool_choice"] == {"type": "none"}
    assert kwargs["output_config"]["effort"] == "low"
    assert "betas" not in kwargs
