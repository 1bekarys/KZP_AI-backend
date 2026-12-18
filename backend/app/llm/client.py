"""Thin wrapper over the Anthropic SDK: one place that knows request parameters."""

from typing import Any, Protocol

import anthropic

from app.core.config import Settings
from app.llm.errors import LLMUnavailableError
from app.llm.prompts import SYSTEM_PROMPT

FALLBACK_BETA = "server-side-fallback-2026-07-01"
MISSING_CREDENTIALS = "LLM credentials are not configured: set ANTHROPIC_API_KEY"


class LLMClient(Protocol):
    model: str

    async def create(
        self,
        *,
        messages: list[dict],
        tools: list[dict],
        output_schema: dict,
        allow_tools: bool = True,
    ) -> Any:
        """Return a Message-like object: .content, .stop_reason, .usage."""
        ...


class AnthropicLLM:
    def __init__(self, settings: Settings):
        kwargs: dict[str, Any] = {"max_retries": 2, "timeout": 120.0}
        if settings.anthropic_api_key is not None and settings.anthropic_api_key.get_secret_value():
            kwargs["api_key"] = settings.anthropic_api_key.get_secret_value()
        # Without a key the SDK resolves ANTHROPIC_API_KEY / an `ant auth login` profile.
        self.client = anthropic.AsyncAnthropic(**kwargs)
        self.model = settings.llm_model
        self.effort = settings.llm_effort
        self.max_tokens = settings.llm_max_tokens
        self.fallback = settings.llm_refusal_fallback

    async def create(
        self,
        *,
        messages: list[dict],
        tools: list[dict],
        output_schema: dict,
        allow_tools: bool = True,
    ) -> Any:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # Static system prompt + tool list form a stable, cacheable prefix.
            "system": [
                {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": messages,
            "tools": tools,
            # Thinking is always on for Opus 5.5; effort controls its depth.
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": output_schema},
            },
        }
        if not allow_tools:
            params["tool_choice"] = {"type": "none"}
        try:
            if self.fallback:
                return await self.client.beta.messages.create(
                    **params, betas=[FALLBACK_BETA], fallbacks="default"
                )
            return await self.client.messages.create(**params)
        except TypeError as exc:
            # The SDK raises TypeError when no API key / auth token / profile is found.
            if "authentication" in str(exc).lower():
                raise LLMUnavailableError(MISSING_CREDENTIALS) from exc
            raise

    async def aclose(self) -> None:
        await self.client.close()
