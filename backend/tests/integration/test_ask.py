"""End-to-end /ask: real tools (SQL + pgvector) driven by a scripted LLM."""

import anthropic
import httpx2
import pytest

from app.main import app
from tests.fakes import Resp, ScriptedLLM, final, last_tool_results, tool_call


@pytest.fixture
def use_llm():
    previous = getattr(app.state, "llm", None)

    def install(llm):
        app.state.llm = llm
        return llm

    yield install
    app.state.llm = previous


def _fmt(price) -> str:
    return f"{int(price):,}".replace(",", " ")


def price_history_script(*, hallucinate_first: bool = False):
    """search_products -> get_price_history -> answer built from the tool's numbers."""
    state = {"answers": 0}

    def script(messages, i) -> Resp:
        if i == 0:
            return tool_call(
                "search_products", {"query": "iphone 18 128", "category": None, "limit": 5}
            )
        if i == 1:
            [found] = last_tool_results(messages)
            pid = found["products"][0]["product_id"]
            return tool_call("get_price_history", {"product_id": pid, "days": 90}, "toolu_2")
        history = next(
            r
            for m in messages
            if m["role"] == "user" and isinstance(m["content"], list)
            for r in [
                __import__("json").loads(b["content"])
                for b in m["content"]
                if b.get("type") == "tool_result"
            ]
            if "stats" in r
        )
        st = history["stats"]
        state["answers"] += 1
        end_price = (
            "999 999" if hallucinate_first and state["answers"] == 1 else _fmt(st["end_price"])
        )
        text = (
            f"За 90 дней цена iPhone 18 128GB изменилась с {_fmt(st['start_price'])} ₸ "
            f"до {end_price} ₸ ({st['change_pct']}%) [Q2]."
        )
        return final(text, evidence=["Q1", "Q2"], product_ids=[history["product"]["product_id"]])

    return script


async def test_price_history_question_end_to_end(client, use_llm):
    llm = use_llm(ScriptedLLM(price_history_script()))
    resp = await client.post(
        "/api/v1/ask",
        json={"question": "Как изменилась цена на iPhone 18 за 3 месяца?", "debug": True},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["intent"] == "price_history"
    assert body["grounding"]["passed"] is True, (body["answer"], body["grounding"])
    assert body["grounding"]["numbers_checked"] >= 2
    assert [c["id"] for c in body["citations"]] == ["Q1", "Q2"]
    assert {c["kind"] for c in body["citations"]} == {"sql"}
    assert set(body["data"]) == {"Q2"}  # chart data for the cited SQL result
    assert len(body["data"]["Q2"]["daily"]) == 90

    trace = body["trace"]
    assert [c["stop_reason"] for c in trace["llm_calls"]] == ["tool_use", "tool_use", "end_turn"]
    assert [t["name"] for t in trace["tool_calls"]] == ["search_products", "get_price_history"]
    assert trace["tool_calls"][1]["output"]["evidence_id"] == "Q2"
    assert body["usage"]["input_tokens"] == 300

    # The model sees the latest data day and strict tool schemas.
    first_user = llm.calls[0].messages[0]["content"]
    assert "Latest price data day: 2026-12-01" in first_user
    assert all(t["strict"] is True for t in llm.calls[0].tools)


async def test_grounding_failure_triggers_one_fix(client, use_llm):
    llm = use_llm(ScriptedLLM(price_history_script(hallucinate_first=True)))
    resp = await client.post(
        "/api/v1/ask", json={"question": "Цена iPhone 18 за квартал?", "debug": True}
    )
    body = resp.json()
    assert body["grounding"]["passed"] is True
    assert body["trace"]["grounding_retries"] == 1
    fix_prompt = llm.calls[3].messages[-1]["content"]
    assert "999 999" in fix_prompt and "grounding" in fix_prompt
    assert "999 999" not in body["answer"]


async def test_explanation_uses_documents(client, use_llm):
    def script(messages, i):
        if i == 0:
            return tool_call(
                "search_documents",
                {
                    "query": "почему iPhone 18 Pro дороже",
                    "product_id": None,
                    "doc_type": None,
                    "top_k": 3,
                },
            )
        [res] = last_tool_results(messages)
        top = res["chunks"][0]
        return final(
            f"Pro дороже из-за камеры и памяти [{top['evidence_id']}].",
            evidence=[top["evidence_id"]],
            intent="explanation",
        )

    use_llm(ScriptedLLM(script))
    body = (await client.post("/api/v1/ask", json={"question": "Почему 18 Pro дороже?"})).json()
    [citation] = body["citations"]
    assert citation["kind"] == "document" and citation["id"] == "D1"
    assert "iPhone 18 Pro" in citation["summary"]
    assert citation["text"]
    assert body["data"] == {}
    assert body["trace"] is None  # debug off


async def test_tool_errors_are_returned_to_the_model(client, use_llm):
    def script(messages, i):
        if i == 0:
            return tool_call("get_price_history", {"product_id": 999999, "days": 90})
        if i == 1:
            [res] = last_tool_results(messages)
            assert "not found" in res["error"]
            return tool_call(
                "find_price_drops",
                {"min_drop_pct": 10, "days": 9999, "category": None, "limit": 5},
                "toolu_2",
            )
        [res] = last_tool_results(messages)
        assert "less than or equal to 365" in res["error"]
        return final("Нет данных по этому товару.", evidence=[], intent="other", confidence="low")

    use_llm(ScriptedLLM(script))
    body = (
        await client.post("/api/v1/ask", json={"question": "цена товара 999999", "debug": True})
    ).json()
    assert [t["is_error"] for t in body["trace"]["tool_calls"]] == [True, True]
    assert body["confidence"] == "low"
    assert body["grounding"]["uncited"] is True


async def test_tool_budget_forces_final_answer(client, use_llm):
    def script(messages, i):
        if i < 6:
            return tool_call(
                "search_products", {"query": "iphone", "category": None, "limit": 1}, f"toolu_{i}"
            )
        return final("Готово [Q1].", evidence=["Q1"], intent="product_lookup")

    llm = use_llm(ScriptedLLM(script))
    body = (await client.post("/api/v1/ask", json={"question": "iphone?"})).json()
    assert body["answer"] == "Готово [Q1]."
    assert [c.allow_tools for c in llm.calls] == [True] * 6 + [False]
    budget_note = llm.calls[6].messages[-1]["content"][-1]
    assert budget_note["type"] == "text" and "budget" in budget_note["text"]


async def test_refusal(client, use_llm):
    use_llm(ScriptedLLM(lambda m, i: Resp([], "refusal")))
    body = (await client.post("/api/v1/ask", json={"question": "что-то запрещённое"})).json()
    assert body["confidence"] == "low"
    assert body["citations"] == []


async def test_llm_disabled_and_auth_errors(client, use_llm):
    use_llm(None)
    resp = await client.post("/api/v1/ask", json={"question": "цена?"})
    assert resp.status_code == 503

    def unauthorized(messages, i):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.AuthenticationError(
            "invalid x-api-key", response=httpx2.Response(401, request=request), body=None
        )

    use_llm(ScriptedLLM(unauthorized))
    resp = await client.post("/api/v1/ask", json={"question": "цена?"})
    assert resp.status_code == 503
    assert "ANTHROPIC_API_KEY" in resp.json()["detail"]
