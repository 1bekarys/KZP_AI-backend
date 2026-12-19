import streamlit as st

from kzp_ui import charts
from kzp_ui.api import ApiError
from kzp_ui.state import categories, get_client, show_api_error


def render() -> None:
    st.header("Цена / производительность")
    st.caption("SQL: текущая цена, делённая на балл производительности. Меньше — выгоднее.")

    try:
        cats = categories()
    except ApiError as exc:
        show_api_error(exc)
        return

    c1, c2 = st.columns([2, 1])
    category = c1.selectbox(
        "Категория", cats, index=cats.index("smartphone") if "smartphone" in cats else 0
    )
    limit = c2.slider("Сколько показать", 3, 20, 10)

    try:
        result = get_client().best_value(category, limit=limit)
    except ApiError as exc:
        show_api_error(exc)
        return

    if not result["items"]:
        st.info("В этой категории нет товаров с баллом производительности.")
        return
    st.caption(f"Данные на {result['as_of']}")
    st.plotly_chart(charts.best_value_figure(result), theme=None)
    with st.expander("Таблица"):
        st.dataframe(charts.best_value_table(result), hide_index=True)
