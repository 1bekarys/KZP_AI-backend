"""LLM orchestrator: the model chooses tools, we execute them, then it writes a cited answer.

Flow for one question:
1. user message (question + latest data day) -> model
2. while the model asks for tools: run them (SQL analytics / RAG), return results
3. final message is JSON (structured output) -> validated with Pydantic
4. grounding check: numbers and citations must come from tool results;
   on failure the model gets one chance to fix its answer
"""

import hashlib
import logging
import time
from typing import Any

import anthropic
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.redis_cache import Cache
from app.core.config import get_settings
from app.llm.client import MISSING_CREDENTIALS, LLMClient
from app.llm.errors import LLMFailedError, LLMUnavailableError
from app.llm.grounding import check_grounding
from app.llm.prompts import grounding_fix_message, user_message
from app.llm.tools import ToolContext, run_tool, tool_definitions
from app.rag.embeddings import EmbeddingProvider
from app.repositories.prices import PriceRepository
from app.schemas.ask import (
    AskResponse,
    AskTrace,
    Citation,
    LLMAnswer,
    LLMCallTrace,
    ToolCallTrace,
)

log = logging.getLogger(__name__)

CHART_TOOLS = {"get_price_history", "find_price_drops", "rank_best_value"}


def _usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    return {
        "input_tokens": getattr(u, "input_tokens", 0) or 0,
        "output_tokens": getattr(u, "output_tokens", 0) or 0,
        "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }


def _final_text(resp: Any) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


class Orchestrator:
    def __init__(
        self, session: AsyncSession, cache: Cache, embedder: EmbeddingProvider, llm: LLMClient
    ):
        self.session = session
        self.cache = cache
        self.embedder = embedder
        self.llm = llm
        self.settings = get_settings()

    async def ask(self, question: str, *, debug: bool = False) -> AskResponse:
        digest = hashlib.sha256(" ".join(question.lower().split()).encode()).hexdigest()[:32]
        key = None if debug else await self.cache.key("ask", q=digest, model=self.llm.model)
        if (cached := await self.cache.get_json(key)) is not None:
            return AskResponse.model_validate({**cached, "cached": True})

        try:
            response = await self._run(question, debug=debug)
        except anthropic.AuthenticationError as exc:
            raise LLMUnavailableError(MISSING_CREDENTIALS) from exc
        except anthropic.APIError as exc:
            raise LLMFailedError(f"LLM request failed: {type(exc).__name__}") from exc

        if response.grounding.passed:
            await self.cache.set_json(
                key, response.model_dump(mode="json"), ttl=self.settings.ask_cache_ttl_seconds
            )
        return response

    async def _run(self, question: str, *, debug: bool) -> AskResponse:
        started = time.perf_counter()
        s = self.settings
        ctx = ToolContext(self.session, self.cache, self.embedder)
        as_of = await PriceRepository(self.session).latest_day()
        tools = tool_definitions()
        schema = anthropic.transform_schema(LLMAnswer)

        messages: list[dict] = [
            {"role": "user", "content": user_message(question, as_of and as_of.isoformat())}
        ]
        llm_calls: list[LLMCallTrace] = []
        tool_calls: list[ToolCallTrace] = []
        tool_outputs: list[Any] = []
        totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        }
        tool_rounds = 0
        fix_attempts = 0
        max_calls = s.llm_max_tool_rounds + s.llm_grounding_retries + 2

        for call_no in range(1, max_calls + 1):
            allow_tools = tool_rounds < s.llm_max_tool_rounds
            t0 = time.perf_counter()
            resp = await self.llm.create(
                messages=messages, tools=tools, output_schema=schema, allow_tools=allow_tools
            )
            usage = _usage(resp)
            for k, v in usage.items():
                totals[k] += v
            llm_calls.append(
                LLMCallTrace(
                    round=call_no,
                    stop_reason=resp.stop_reason,
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    cache_read_tokens=usage["cache_read_tokens"],
                    duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                )
            )

            if resp.stop_reason == "refusal":
                answer = LLMAnswer(
                    answer="Не могу ответить на этот запрос.",
                    intent="other",
                    product_ids=[],
                    evidence=[],
                    confidence="low",
                    limitations="The model declined the request.",
                )
                break
            if resp.stop_reason == "max_tokens":
                raise LLMFailedError("LLM response was cut off (max_tokens)")

            # Keep the assistant turn verbatim (thinking blocks included).
            messages.append({"role": "assistant", "content": resp.content})
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]

            if tool_uses:
                tool_rounds += 1
                results: list[dict] = []
                for block in tool_uses:  # one DB session -> run sequentially
                    content, run = await run_tool(ctx, block.name, dict(block.input))
                    # Grounding pool: what tools returned + the parameters the model chose
                    # (e.g. "за 90 дней" comes from days=90).
                    tool_outputs.extend([run.output, run.input])
                    tool_calls.append(
                        ToolCallTrace(
                            round=call_no,
                            name=run.name,
                            input=run.input,
                            is_error=run.is_error,
                            duration_ms=round(run.duration_ms, 1),
                            output=run.output if debug else None,
                        )
                    )
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": content,
                            "is_error": run.is_error,
                        }
                    )
                if tool_rounds >= s.llm_max_tool_rounds:
                    results.append(
                        {
                            "type": "text",
                            "text": "Tool budget is exhausted. Give the final "
                            "JSON answer now, using only the results above.",
                        }
                    )
                messages.append({"role": "user", "content": results})
                continue

            # Final answer: validate the structured output.
            try:
                answer = LLMAnswer.model_validate_json(_final_text(resp))
            except ValidationError as exc:
                if fix_attempts >= s.llm_grounding_retries:
                    raise LLMFailedError("LLM returned an invalid answer object") from exc
                fix_attempts += 1
                messages.append(
                    {"role": "user", "content": "Return the answer as the JSON object only."}
                )
                continue

            report = check_grounding(answer.answer, tool_outputs, question, set(ctx.evidence))
            if not report.passed and fix_attempts < s.llm_grounding_retries:
                fix_attempts += 1
                log.info("grounding failed, asking for a fix: %s", report)
                messages.append(
                    {
                        "role": "user",
                        "content": grounding_fix_message(
                            report.unsupported_numbers, report.unknown_citations
                        ),
                    }
                )
                continue
            break
        else:
            raise LLMFailedError("LLM did not finish within the call budget")

        report = check_grounding(answer.answer, tool_outputs, question, set(ctx.evidence))
        supports = {e.source_id: e.supports for e in answer.evidence}
        cited_ids = set(supports) | {c for c in ctx.evidence if f"[{c}]" in answer.answer}
        citations = [
            Citation(
                id=ev.id,
                kind=ev.kind,
                tool=ev.tool,
                args=ev.args,
                summary=ev.summary,
                supports=supports.get(ev.id),
                text=ev.data.get("text") if ev.kind == "document" else None,
            )
            for ev in ctx.evidence.values()
            if ev.id in cited_ids
        ]
        data = {
            ev.id: ev.data
            for ev in ctx.evidence.values()
            if ev.tool in CHART_TOOLS and ev.id in cited_ids
        }

        return AskResponse(
            question=question,
            answer=answer.answer,
            intent=answer.intent,
            confidence=answer.confidence,
            limitations=answer.limitations,
            product_ids=answer.product_ids,
            citations=citations,
            grounding=report,
            data=data,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            usage=totals,
            trace=AskTrace(
                model=self.llm.model,
                llm_calls=llm_calls,
                tool_calls=tool_calls,
                grounding_retries=fix_attempts,
            )
            if debug
            else None,
        )
