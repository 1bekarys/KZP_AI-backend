"""Document use cases: create (dedup by content hash) and dispatch indexing."""

import logging

from fastapi import BackgroundTasks
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import DomainError
from app.db.models import Product
from app.db.models_rag import Document
from app.db.session import get_sessionmaker
from app.rag.chunking import ChunkerConfig
from app.rag.embeddings import EmbeddingProvider
from app.rag.indexer import IndexResult, content_hash, index_document
from app.schemas.rag import DocumentIn

log = logging.getLogger(__name__)


def chunker_config() -> ChunkerConfig:
    s = get_settings()
    return ChunkerConfig(max_tokens=s.chunk_max_tokens, overlap_tokens=s.chunk_overlap_tokens)


async def create_document(session: AsyncSession, payload: DocumentIn) -> tuple[Document, bool]:
    digest = content_hash(payload.content)
    existing = await session.scalar(select(Document).where(Document.content_hash == digest))
    if existing is not None:
        return existing, True

    product_id = None
    if payload.product_sku:
        product_id = await session.scalar(
            select(Product.id).where(Product.sku == payload.product_sku)
        )
        if product_id is None:
            raise DomainError(f"Unknown product_sku {payload.product_sku!r}")

    doc = Document(
        title=payload.title,
        doc_type=payload.doc_type,
        product_id=product_id,
        source=payload.source,
        content=payload.content,
        content_hash=digest,
        status="pending",
    )
    session.add(doc)
    await session.commit()
    await session.refresh(doc)
    return doc, False


async def index_in_new_session(document_id: int, embedder: EmbeddingProvider) -> IndexResult:
    """Entry point for background execution: its own session, never the request's."""
    async with get_sessionmaker()() as session:
        return await index_document(session, document_id, embedder, chunker_config())


async def dispatch_indexing(
    document_id: int,
    *,
    background: BackgroundTasks,
    embedder: EmbeddingProvider,
    arq_pool,
) -> str:
    """Queue mode -> arq worker (survives API restarts); inline -> after-response task."""
    if get_settings().ingest_mode == "queue" and arq_pool is not None:
        await arq_pool.enqueue_job("index_document_job", document_id)
        return "queue"
    background.add_task(index_in_new_session, document_id, embedder)
    return "inline"
