import streamlit as st

from kzp_ui import charts
from kzp_ui.api import ApiError
from kzp_ui.state import categories, get_client, products, show_api_error


def render() -> None:
    st.header("История цен")
    st.caption("Прямой SQL-запрос: дневной минимум по магазинам, без участия LLM.")

    try:
        cats = categories()
    except ApiError as exc:
        show_api_error(exc)
        return

    c1, c2, c3 = st.columns([1, 2, 1])
    category = c1.selectbox(
        "Категория", cats, index=cats.index("smartphone") if "smartphone" in cats else 0
    )
    items = products(category)
    if not items:
        st.info("В категории нет товаров.")
        return
    by_name = {p["name"]: p for p in items}
    name = c2.selectbox("Товар", list(by_name))
    days = c3.select_slider("Период, дней", options=[30, 60, 90, 180, 365], value=90)

    try:
        history = get_client().price_history(by_name[name]["id"], days=days)
    except ApiError as exc:
        show_api_error(exc)
        return

    s = history["stats"]
    top = st.columns(2)
    top[0].metric(f"Цена на {s['period_end']}", charts.fmt_kzt(s["end_price"]))
    top[1].metric(
        f"Изменение за {days} дн.",
        charts.fmt_kzt(s["change_abs"]),
        delta=f"{s['change_pct']:+.2f}%".replace(".", ","),
        delta_color="inverse",  # a falling price is good news for a buyer
        help=f"С {s['period_start']}: {charts.fmt_kzt(s['start_price'])}",
    )
    bottom = st.columns(2)
    bottom[0].metric("Минимум", charts.fmt_kzt(s["min_price"]), help=f"{s['min_price_day']}")
    bottom[1].metric("Максимум", charts.fmt_kzt(s["max_price"]), help=f"{s['max_price_day']}")

    st.plotly_chart(charts.price_history_figure(history), theme=None)
    with st.expander("Таблица"):
        st.dataframe(charts.price_history_table(history), hide_index=True)
