"""Shared Streamlit resources: one API client per process, short-lived catalog caches."""

import streamlit as st

from kzp_ui.api import ApiClient, ApiError
from kzp_ui.config import load_settings


@st.cache_resource
def get_client() -> ApiClient:
    s = load_settings()
    return ApiClient(s.api_base_url, timeout=s.request_timeout, ask_timeout=s.ask_timeout)


@st.cache_data(ttl=300, show_spinner=False)
def categories() -> list[str]:
    return get_client().categories()


@st.cache_data(ttl=300, show_spinner=False)
def products(category: str | None = None) -> list[dict]:
    return get_client().products(category=category, limit=100)["items"]


def show_api_error(exc: ApiError) -> None:
    if exc.status == 503:
        st.warning(f"Сервис временно недоступен: {exc.message}", icon=":material/cloud_off:")
    elif exc.status == 404:
        st.info(exc.message, icon=":material/search_off:")
    elif exc.status is None:
        st.error(
            f"Нет связи с API ({load_settings().api_base_url}): {exc.message}",
            icon=":material/wifi_off:",
        )
    else:
        st.error(f"Ошибка API {exc.status}: {exc.message}", icon=":material/error:")
