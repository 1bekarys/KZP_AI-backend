import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health
from app.api.v1 import router as v1_router
from app.cache.redis_cache import Cache
from app.core.config import get_settings
from app.core.errors import DomainError
from app.core.logging import setup_logging
from app.db.session import dispose_engine, init_engine
from app.llm.client import AnthropicLLM
from app.rag.embeddings import build_embedder

log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    init_engine()
    app.state.cache = Cache.from_url(settings.redis_url, settings.cache_ttl_seconds)
    app.state.embedder = build_embedder(settings)
    app.state.llm = AnthropicLLM(settings) if settings.llm_enabled else None
    app.state.arq_pool = None
    if settings.ingest_mode == "queue" and settings.redis_url:
        app.state.arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    log.info(
        "started env=%s embedder=%s ingest=%s",
        settings.environment,
        app.state.embedder.model_name,
        settings.ingest_mode,
    )
    yield
    if app.state.arq_pool is not None:
        await app.state.arq_pool.aclose()
    if app.state.llm is not None:
        await app.state.llm.aclose()
    if hasattr(app.state.embedder, "aclose"):
        await app.state.embedder.aclose()
    await app.state.cache.close()
    await dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["x-request-id"] = request_id
        log.info(
            "%s %s -> %d %.1fms rid=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    @app.exception_handler(DomainError)
    async def domain_error_handler(_: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    app.include_router(health.router)
    app.include_router(v1_router)
    return app


app = create_app()
