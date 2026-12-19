import pandas as pd
import streamlit as st

from kzp_ui import charts
from kzp_ui.api import ApiError
from kzp_ui.state import get_client, show_api_error

DOC_TYPES = ["Все", "review", "spec", "market_note", "store_policy", "other"]


def render() -> None:
    st.header("RAG: поиск по документам")
    st.caption(
        "Каждый этап retrieval отдельно: эмбеддинг запроса → kNN в pgvector → "
        "фильтр по порогу → контекст для LLM. Здесь только поиск, без LLM."
    )

    with st.form("rag"):
        query = st.text_input("Запрос", "Почему iPhone 18 Pro дороже обычного iPhone 18?")
        c1, c2, c3 = st.columns(3)
        top_k = c1.slider("top_k", 1, 20, 5)
        min_score = c2.slider("min_score", 0.0, 1.0, 0.2, 0.05)
        doc_type = c3.selectbox("Тип документа", DOC_TYPES)
        submitted = st.form_submit_button("Искать", type="primary")

    if submitted and query.strip():
        try:
            st.session_state["rag_trace"] = get_client().rag_search(
                query.strip(),
                top_k=top_k,
                min_score=min_score,
                doc_type=None if doc_type == "Все" else doc_type,
            )
        except ApiError as exc:
            show_api_error(exc)

    trace = st.session_state.get("rag_trace")
    if trace:
        _render_trace(trace)

    with st.expander("Проиндексированные документы"):
        try:
            docs = get_client().documents()
        except ApiError as exc:
            show_api_error(exc)
        else:
            cols = ["id", "title", "doc_type", "status", "chunk_count", "embedding_model"]
            st.dataframe(pd.DataFrame(docs, columns=cols), hide_index=True)


def _render_trace(trace: dict) -> None:
    t = trace["timings_ms"]
    st.subheader("1. Эмбеддинг запроса")
    c1, c2, c3 = st.columns(3)
    c1.metric("Модель", trace["embedding_model"])
    c2.metric("Из кэша Redis", "да" if trace["query_embedding_cached"] else "нет")
    c3.metric("Время", f"{t.get('embed_query', 0):.1f} мс")
    preview = ", ".join(f"{v:+.3f}" for v in trace["query_embedding_preview"])
    st.code(f"[{preview}, …]  # первые 8 из 1024 измерений", language="python")
    if trace["embedding_model"].startswith("hashing"):
        st.caption(
            "Офлайн hashing-эмбеддинг разреженный, поэтому первые измерения часто нулевые. "
            "С EMBEDDING_PROVIDER=voyage вектор плотный."
        )

    st.subheader("2. Векторный поиск (pgvector, cosine)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Кандидатов от kNN", trace["candidates"])
    c2.metric(f"Выше min_score {trace['min_score']}", len(trace["hits"]))
    c3.metric("Время", f"{t.get('vector_search', 0):.1f} мс")
    if trace["filters"]:
        st.caption(f"Фильтры: {trace['filters']}")
    if trace["hits"]:
        st.plotly_chart(charts.rag_scores_figure(trace), theme=None)
        for h in trace["hits"]:
            section = (h.get("heading") or "").split(" > ")[-1]
            with st.expander(
                f"#{h['rank']} · {h['score']:.3f} · {h['document_title']} · {section}"
            ):
                st.markdown(h["text"])
    else:
        st.info("Ни один фрагмент не прошёл порог min_score.")

    st.subheader("3. Контекст для LLM")
    ctx = trace["context"]
    c1, c2 = st.columns(2)
    c1.metric("Токенов (оценка)", ctx["token_estimate"])
    c2.metric("Отброшено по бюджету", ctx["dropped_for_budget"])
    st.text_area("Текст контекста с метками [S#]", ctx["text"], height=260, disabled=True)

    st.caption("Время по этапам: " + ", ".join(f"{k} {v:.1f} мс" for k, v in t.items()))
