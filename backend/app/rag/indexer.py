"""Indexing (chunk -> embed -> store), run by the worker or a background task."""

import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import delete, insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models_rag import Chunk, Document
from app.rag.chunking import ChunkerConfig, chunk_markdown
from app.rag.embeddings import EmbeddingProvider

log = logging.getLogger(__name__)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()


def embedding_input(title: str, heading: str | None, text: str) -> str:
    """Contextual chunk header: the vector also "knows" which document/section it is from."""
    header = f"{title} — {heading}" if heading else title
    return f"{header}\n\n{text}"


@dataclass
class IndexResult:
    document_id: int
    status: str
    chunks: int = 0
    embedding_model: str | None = None
    error: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


async def index_document(
    session: AsyncSession,
    document_id: int,
    embedder: EmbeddingProvider,
    cfg: ChunkerConfig | None = None,
) -> IndexResult:
    doc = await session.get(Document, document_id)
    if doc is None:
        return IndexResult(document_id, "missing", error="document not found")

    doc.status, doc.error = "indexing", None
    await session.commit()
    timings: dict[str, float] = {}

    try:
        t0 = time.perf_counter()
        chunks = chunk_markdown(doc.content, cfg)
        timings["chunk"] = (time.perf_counter() - t0) * 1000
        if not chunks:
            raise ValueError("document produced no chunks")

        t0 = time.perf_counter()
        vectors = await embedder.embed(
            [embedding_input(doc.title, c.heading, c.text) for c in chunks], "document"
        )
        timings["embed"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        await session.execute(delete(Chunk).where(Chunk.document_id == doc.id))
        await session.execute(
            insert(Chunk),
            [
                {
                    "document_id": doc.id,
                    "chunk_index": c.index,
                    "heading": c.heading,
                    "text": c.text,
                    "token_estimate": c.token_estimate,
                    "embedding": vec,
                    "embedding_model": embedder.model_name,
                }
                for c, vec in zip(chunks, vectors, strict=True)
            ],
        )
        doc.status = "ready"
        doc.chunk_count = len(chunks)
        doc.embedding_model = embedder.model_name
        doc.indexed_at = datetime.now(UTC)
        await session.commit()
        timings["store"] = (time.perf_counter() - t0) * 1000
        log.info("indexed document %s: %d chunks %s", doc.id, len(chunks), timings)
        return IndexResult(doc.id, "ready", len(chunks), embedder.model_name, timings_ms=timings)
    except Exception as exc:
        log.exception("indexing document %s failed", document_id)
        await session.rollback()
        doc = await session.get(Document, document_id)
        if doc is not None:
            doc.status, doc.error = "failed", f"{type(exc).__name__}: {exc}"[:2000]
            await session.commit()
        return IndexResult(document_id, "failed", error=str(exc), timings_ms=timings)
