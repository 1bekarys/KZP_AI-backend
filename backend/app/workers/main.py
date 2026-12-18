"""arq worker: `arq app.workers.main.WorkerSettings`.

Indexing (chunking + embedding API calls) runs here, outside the request path,
with retries; the API only stores the document and enqueues its id.
"""

import logging

from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import dispose_engine, init_engine
from app.rag.documents import index_in_new_session
from app.rag.embeddings import build_embedder

log = logging.getLogger("worker")


async def startup(ctx: dict) -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    init_engine()
    ctx["embedder"] = build_embedder(settings)
    log.info("worker started, embedder=%s", ctx["embedder"].model_name)


async def shutdown(ctx: dict) -> None:
    embedder = ctx.get("embedder")
    if hasattr(embedder, "aclose"):
        await embedder.aclose()
    await dispose_engine()


async def index_document_job(ctx: dict, document_id: int) -> dict:
    result = await index_in_new_session(document_id, ctx["embedder"])
    return {"document_id": result.document_id, "status": result.status, "chunks": result.chunks}


def _redis_settings() -> RedisSettings:
    url = get_settings().redis_url or "redis://localhost:6379/0"
    return RedisSettings.from_dsn(url)


class WorkerSettings:
    functions = [index_document_job]  # noqa: RUF012
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = _redis_settings()
    max_jobs = 4
    job_timeout = 300
