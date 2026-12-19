# ---- build stage ----
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
COPY kzp_ui ./kzp_ui
RUN pip install .

# ---- runtime stage ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH" PORT=8501 \
    API_BASE_URL=http://api:8000
WORKDIR /srv

RUN useradd --create-home --uid 10001 app
COPY --from=builder /opt/venv /opt/venv
COPY .streamlit ./.streamlit
COPY kzp_ui ./kzp_ui
COPY app.py ./

USER app
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/_stcore/health')"

# Cloud Run passes $PORT; Streamlit needs WebSockets, which Cloud Run supports.
CMD ["sh", "-c", "streamlit run app.py --server.port ${PORT} --server.address 0.0.0.0"]
