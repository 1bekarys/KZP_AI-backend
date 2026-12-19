import json

import pandas as pd
import streamlit as st

from kzp_ui import charts
from kzp_ui.api import ApiError
from kzp_ui.state import get_client, show_api_error

EXAMPLES = [
    "Как изменилась цена на iPhone 18 за 3 месяца?",
    "Какой смартфон лучший по соотношению цена/производительность?",
    "Какие товары подешевели больше чем на 15% за последний месяц?",
    "Почему iPhone 18 Pro дороже, чем Galaxy S26?",
]

INTENTS = {
    "price_history": "история цены",
    "price_drops": "снижение цен",
    "best_value": "цена/производительность",
    "explanation": "объяснение",
    "product_lookup": "поиск товара",
    "other": "другое",
}
CONFIDENCE = {
    "high": (":material/check_circle:", "высокая"),
    "medium": (":material/info:", "средняя"),
    "low": (":material/warning:", "низкая"),
}


def _pick_example() -> None:
    if st.session_state.get("example"):
        st.session_state["question"] = st.session_state["example"]


def render() -> None:
    st.header("Вопрос по ценам")
    st.caption(
        "LLM-оркестратор сам выбирает инструменты: числа приходят из SQL [Q#], "
        "объяснения — из документов через RAG [D#]. Каждое число в ответе проверяется."
    )

    st.pills(
        "Примеры", EXAMPLES, key="example", on_change=_pick_example, label_visibility="collapsed"
    )
    with st.form("ask"):
        question = st.text_area(
            "Вопрос",
            key="question",
            height=80,
            placeholder="Например: какие ноутбуки подешевели за месяц?",
        )
        submitted = st.form_submit_button("Спросить", type="primary")

    if submitted and question.strip():
        with st.spinner("Модель вызывает инструменты и собирает ответ…"):
            try:
                st.session_state["ask_result"] = get_client().ask(question.strip(), debug=True)
            except ApiError as exc:
                st.session_state.pop("ask_result", None)
                show_api_error(exc)
                if exc.status == 503:
                    st.caption(
                        "Чтобы включить ответы модели, задайте ANTHROPIC_API_KEY в ./.env "
                        "и перезапустите стек. Страницы аналитики и RAG работают без ключа."
                    )

    result = st.session_state.get("ask_result")
    if result:
        tab_answer, tab_sources, tab_trace = st.tabs(["Ответ", "Источники", "Trace"])
        with tab_answer:
            _render_answer(result)
        with tab_sources:
            _render_sources(result)
        with tab_trace:
            _render_trace(result)


def _render_answer(r: dict) -> None:
    g = r["grounding"]
    icon, label = CONFIDENCE[r["confidence"]]
    badges = [
        f":gray-badge[{INTENTS.get(r['intent'], r['intent'])}]",
        f":blue-badge[{icon} уверенность: {label}]",
        f":green-badge[:material/verified: числа подтверждены ({g['numbers_checked']})]"
        if g["passed"]
        else ":red-badge[:material/report: есть неподтверждённые числа]",
    ]
    if r["cached"]:
        badges.append(":gray-badge[:material/bolt: из кэша]")
    badges.append(f":gray-badge[{r['latency_ms'] / 1000:.1f} с]")
    st.markdown(" ".join(badges))

    st.markdown(r["answer"])
    if r["limitations"]:
        st.caption(f"Ограничения: {r['limitations']}")
    if not g["passed"]:
        st.warning(
            "Проверка не нашла в данных: "
            + ", ".join(g["unsupported_numbers"] + g["unknown_citations"]),
            icon=":material/report:",
        )

    for eid, title, fig, table in charts.evidence_charts(r):
        st.subheader(f"[{eid}] {title}")
        st.plotly_chart(fig, theme=None, key=f"ev-{eid}")
        with st.expander("Таблица"):
            st.dataframe(table, hide_index=True)


def _render_sources(r: dict) -> None:
    if not r["citations"]:
        st.info("Ответ не ссылается на источники.")
        return
    for c in r["citations"]:
        kind = "SQL" if c["kind"] == "sql" else "Документ"
        with st.container(border=True):
            st.markdown(f"**[{c['id']}]** · {kind} · `{c['tool']}` — {c['summary']}")
            if c.get("supports"):
                st.caption(f"Подтверждает: {c['supports']}")
            st.code(json.dumps(c["args"], ensure_ascii=False), language="json")
            if c.get("text"):
                st.markdown(c["text"])


def _render_trace(r: dict) -> None:
    trace = r.get("trace")
    if not trace:
        st.info("Trace есть только у ответов, посчитанных заново (не из кэша).")
        return
    u = r["usage"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Модель", trace["model"])
    c2.metric("Вызовов LLM", len(trace["llm_calls"]))
    c3.metric("Вызовов инструментов", len(trace["tool_calls"]))
    c4.metric("Токены in / out", f"{u.get('input_tokens', 0)} / {u.get('output_tokens', 0)}")
    c5.metric("Повторов grounding", trace["grounding_retries"])

    st.subheader("Шаги оркестрации")
    st.plotly_chart(charts.trace_timeline_figure(trace), theme=None, key="trace-timeline")
    steps = pd.DataFrame(charts.trace_steps(trace))
    if not steps.empty:
        with st.expander("Таблица шагов"):
            st.dataframe(steps, hide_index=True)

    st.subheader("Вызовы инструментов")
    for t in trace["tool_calls"]:
        status = ":red-badge[ошибка]" if t["is_error"] else ":green-badge[ok]"
        with st.expander(f"Раунд {t['round']} · {t['name']} · {t['duration_ms']:.0f} мс"):
            st.markdown(status)
            st.markdown("**Аргументы**")
            st.json(t["input"])
            st.markdown("**Результат, переданный модели**")
            st.json(t.get("output") or {}, expanded=False)

    st.subheader("Проверка grounding")
    st.json(r["grounding"])
