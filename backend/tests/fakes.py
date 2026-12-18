"""Scripted stand-in for the Anthropic client: deterministic, offline, inspectable."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Block:
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict | None = None


@dataclass
class Usage:
    input_tokens: int = 100
    output_tokens: int = 20
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class Resp:
    content: list[Block]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)


def tool_call(name: str, args: dict, call_id: str = "toolu_1") -> Resp:
    return Resp([Block("tool_use", id=call_id, name=name, input=args)], "tool_use")


def final(
    answer: str,
    *,
    evidence: list[str],
    intent: str = "price_history",
    product_ids: list[int] | None = None,
    confidence: str = "high",
) -> Resp:
    payload = {
        "answer": answer,
        "intent": intent,
        "product_ids": product_ids or [],
        "evidence": [{"source_id": e, "supports": "answer"} for e in evidence],
        "confidence": confidence,
        "limitations": "",
    }
    return Resp([Block("text", text=json.dumps(payload, ensure_ascii=False))], "end_turn")


def last_tool_results(messages: list[dict]) -> list[dict]:
    """Parsed JSON of the tool_result blocks in the latest user message."""
    content = messages[-1]["content"]
    if not isinstance(content, list):
        return []
    return [json.loads(b["content"]) for b in content if b.get("type") == "tool_result"]


@dataclass
class Call:
    messages: list[dict]
    tools: list[dict]
    allow_tools: bool


class ScriptedLLM:
    """`script(messages, call_index)` returns the next response."""

    model = "scripted-llm"

    def __init__(self, script: Callable[[list[dict], int], Resp]):
        self.script = script
        self.calls: list[Call] = []

    async def create(self, *, messages, tools, output_schema, allow_tools=True) -> Any:
        self.calls.append(Call(list(messages), tools, allow_tools))
        return self.script(messages, len(self.calls) - 1)
