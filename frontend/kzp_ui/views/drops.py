import streamlit as st

from kzp_ui import charts
from kzp_ui.api import ApiError
from kzp_ui.state import categories, get_client, show_api_error


def render() -> None:
    st.header("Снижение цен")
    st.caption("SQL: текущая цена против минимальной цены в начале окна.")

    try:
        cats = categories()
    except ApiError as exc:
        show_api_error(exc)
        return

    c1, c2, c3 = st.columns(3)
    min_drop = c1.slider("Минимальное снижение, %", 1, 50, 10)
    days = c2.select_slider("За период, дней", options=[7, 14, 30, 60, 90, 180], value=30)
    category = c3.selectbox("Категория", ["Все", *cats])

    try:
        result = get_client().price_drops(
            min_drop_pct=min_drop, days=days, category=None if category == "Все" else category
        )
    except ApiError as exc:
        show_api_error(exc)
        return

    if not result["items"]:
        st.info(f"Нет товаров, подешевевших на {min_drop}% и больше за {days} дней.")
        return
    st.caption(f"Данные на {result['as_of']} · найдено товаров: {len(result['items'])}")
    st.plotly_chart(charts.price_drops_figure(result), theme=None)
    with st.expander("Таблица"):
        st.dataframe(charts.price_drops_table(result), hide_index=True)
