"""Semantic search (stage 3): query embedding -> pgvector cosine kNN -> filtered hits."""

import hashlib
import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.redis_cache import Cache
from app.db.models_rag import Chunk, Document
from app.rag.context import build_context
from app.rag.embeddings import EmbeddingProvider
from app.schemas.rag import RagHit, RagTrace

QUERY_EMBEDDING_TTL = 24 * 3600


@dataclass(frozen=True)
class SearchFilters:
    product_id: int | None = None
    doc_type: str | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class Retriever:
    def __init__(self, session: AsyncSession, embedder: EmbeddingProvider, cache: Cache):
        self.session = session
        self.embedder = embedder
        self.cache = cache

    async def _embed_query(self, query: str) -> tuple[list[float], bool]:
        """Query vectors are cached: repeated questions skip the embedding API call."""
        digest = hashlib.sha256(query.strip().lower().encode()).hexdigest()[:32]
        key = None
        if self.cache.redis is not None:
            key = f"kzprice:qemb:{self.embedder.model_name}:{digest}"
            cached = await self.cache.get_json(key)
            if cached is not None:
                return cached, True
        [vector] = await self.embedder.embed([query], "query")
        await self.cache.set_json(key, vector, ttl=QUERY_EMBEDDING_TTL)
        return vector, False

    async def nearest(
        self, vector: list[float], top_k: int, filters: SearchFilters
    ) -> list[RagHit]:
        distance = Chunk.embedding.cosine_distance(vector)
        stmt = (
            select(Chunk, Document, (1 - distance).label("score"))
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.embedding_model == self.embedder.model_name, Document.status == "ready")
            .order_by(distance)
            .limit(top_k)
        )
        if filters.product_id is not None:
            stmt = stmt.where(Document.product_id == filters.product_id)
        if filters.doc_type is not None:
            stmt = stmt.where(Document.doc_type == filters.doc_type)

        rows = await self.session.execute(stmt)
        return [
            RagHit(
                rank=rank,
                score=round(float(score), 4),
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                document_id=doc.id,
                document_title=doc.title,
                doc_type=doc.doc_type,
                product_id=doc.product_id,
                heading=chunk.heading,
                text=chunk.text,
            )
            for rank, (chunk, doc, score) in enumerate(rows, start=1)
        ]

    async def search(
        self,
        query: str,
        *,
        top_k: int,
        min_score: float,
        filters: SearchFilters,
        context_max_tokens: int,
    ) -> RagTrace:
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        vector, cached = await self._embed_query(query)
        timings["embed_query"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        candidates = await self.nearest(vector, top_k, filters)
        timings["vector_search"] = (time.perf_counter() - t0) * 1000

        hits = [h for h in candidates if h.score >= min_score]

        t0 = time.perf_counter()
        context = build_context(hits, context_max_tokens)
        timings["build_context"] = (time.perf_counter() - t0) * 1000

        return RagTrace(
            query=query,
            embedding_model=self.embedder.model_name,
            top_k=top_k,
            min_score=min_score,
            filters=filters.as_dict(),
            query_embedding_preview=[round(x, 4) for x in vector[:8]],
            query_embedding_cached=cached,
            candidates=len(candidates),
            hits=hits,
            context=context,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
        )
