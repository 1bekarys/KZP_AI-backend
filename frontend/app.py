"""Streamlit entrypoint: streamlit run app.py"""

import streamlit as st

from kzp_ui.api import ApiError
from kzp_ui.config import load_settings
from kzp_ui.state import get_client
from kzp_ui.views import ask, drops, history, rag, value

st.set_page_config(
    page_title="KZ Price Intelligence", page_icon=":material/monitoring:", layout="wide"
)

PAGES = {
    "Вопрос": (":material/forum:", ask.render),
    "История цен": (":material/show_chart:", history.render),
    "Снижение цен": (":material/trending_down:", drops.render),
    "Цена / производительность": (":material/leaderboard:", value.render),
    "RAG-поиск": (":material/manage_search:", rag.render),
}

with st.sidebar:
    st.title("KZ Price Intelligence")
    st.caption("Цены на электронику в Казахстане: SQL-аналитика, RAG и LLM.")
    page = st.radio(
        "Раздел",
        list(PAGES),
        format_func=lambda p: f"{PAGES[p][0]} {p}",
        label_visibility="collapsed",
    )
    st.divider()
    try:
        ready = get_client().ready()
        checks = ready.get("checks", {})
        ok = ready.get("status") == "ok"
        st.markdown(
            ":green-badge[:material/check_circle: API готов]"
            if ok
            else ":orange-badge[:material/warning: API деградирован]"
        )
        st.caption(" · ".join(f"{k}: {v}" for k, v in checks.items()))
    except ApiError as exc:
        st.markdown(":red-badge[:material/cloud_off: API недоступен]")
        st.caption(exc.message)
    st.caption(f"API: `{load_settings().api_base_url}`")
    st.caption("Магазины и цены синтетические, для демонстрации.")

PAGES[page][1]()
