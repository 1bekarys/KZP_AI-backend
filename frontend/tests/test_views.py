"""Smoke tests: every page renders against a fake API client, without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from kzp_ui import state
from kzp_ui.api import ApiError
from kzp_ui.views import ask, drops, history, rag, value

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakeClient:
    def __init__(self, history, drops, best, ask_response, ask_error=None):
        self._history, self._drops, self._best = history, drops, best
        self._ask, self._ask_error = ask_response, ask_error

    def ready(self):
        return {"status": "ok", "checks": {"database": "ok", "cache": "ok"}}

    def categories(self):
        return ["laptop", "smartphone"]

    def products(self, q=None, category=None, limit=100):
        return {"items": [self._history["product"]], "total": 1}

    def price_history(self, product_id, days=90):
        return self._history

    def price_drops(self, min_drop_pct, days, category=None, limit=20):
        return self._drops

    def best_value(self, category, limit=10):
        return self._best

    def documents(self, limit=100):
        return []

    def rag_search(self, query, top_k=None, min_score=None, doc_type=None):
        return {
            "query": query,
            "embedding_model": "hashing-v1",
            "top_k": 5,
            "min_score": 0.2,
            "filters": {},
            "query_embedding_preview": [0.0] * 8,
            "query_embedding_cached": False,
            "candidates": 1,
            "hits": [
                {
                    "rank": 1,
                    "score": 0.5,
                    "chunk_id": 1,
                    "chunk_index": 0,
                    "document_id": 1,
                    "document_title": "Обзор",
                    "doc_type": "review",
                    "product_id": 1,
                    "heading": "Обзор > Цена",
                    "text": "Текст",
                }
            ],
            "context": {
                "text": "[S1] Текст",
                "sources": [],
                "token_estimate": 3,
                "dropped_for_budget": 0,
            },
            "timings_ms": {"embed_query": 1.0, "vector_search": 2.0},
        }

    def ask(self, question, debug=True):
        if self._ask_error:
            raise self._ask_error
        return self._ask


@pytest.fixture
def fake(monkeypatch, history_rest, drops_result, best_value_result, ask_response):
    client = FakeClient(history_rest, drops_result, best_value_result, ask_response)
    for module in (state, ask, drops, history, rag, value):
        monkeypatch.setattr(module, "get_client", lambda: client)
    state.categories.clear()
    state.products.clear()
    return client


def run_page(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize(
    ("page", "charts"),
    [("История цен", 1), ("Снижение цен", 1), ("Цена / производительность", 1)],
)
def test_analytics_pages_render_a_chart(fake, page, charts):
    at = run_page(page)
    assert len(at.get("plotly_chart")) == charts


def test_history_page_shows_stats(fake):
    at = run_page("История цен")
    labels = [m.label for m in at.metric]
    assert "Минимум" in labels and "Максимум" in labels


def test_ask_page_renders_answer_charts_and_trace(fake):
    at = run_page("Вопрос")
    at.text_area(key="question").input("Как изменилась цена?")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Ответ", "Источники", "Trace"]
    assert any("Цена снизилась на 4%" in m.value for m in at.markdown)
    # two cited SQL results (history + drops) and the trace timeline
    assert len(at.get("plotly_chart")) == 3


def test_ask_page_explains_missing_llm_key(fake):
    fake._ask_error = ApiError("LLM credentials are not configured", status=503)
    at = run_page("Вопрос")
    at.text_area(key="question").input("Вопрос?")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert "LLM credentials" in at.warning[0].value
    assert not at.tabs


def test_rag_page_shows_each_stage(fake):
    at = run_page("RAG-поиск")
    at.button[0].click().run()
    assert not at.exception, at.exception
    headers = [h.value for h in at.subheader]
    assert headers == [
        "1. Эмбеддинг запроса",
        "2. Векторный поиск (pgvector, cosine)",
        "3. Контекст для LLM",
    ]
