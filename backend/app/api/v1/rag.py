"""Endpoints that expose each RAG stage on its own, for debugging and demos."""

from fastapi import APIRouter

from app.api.deps import RetrieverDep
from app.core.config import get_settings
from app.rag.chunking import ChunkerConfig, chunk_markdown
from app.rag.retriever import SearchFilters
from app.schemas.rag import ChunkOut, ChunkPreviewIn, ChunkPreviewOut, RagSearchIn, RagTrace

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/chunk-preview", response_model=ChunkPreviewOut)
async def chunk_preview(payload: ChunkPreviewIn) -> ChunkPreviewOut:
    """Stage 1 only: how a text would be chunked (nothing is stored or embedded)."""
    s = get_settings()
    cfg = ChunkerConfig(
        max_tokens=payload.max_tokens or s.chunk_max_tokens,
        overlap_tokens=(
            payload.overlap_tokens if payload.overlap_tokens is not None else s.chunk_overlap_tokens
        ),
    )
    cfg = ChunkerConfig(cfg.max_tokens, min(cfg.overlap_tokens, cfg.max_tokens - 1))
    chunks = chunk_markdown(payload.content, cfg)
    return ChunkPreviewOut(
        max_tokens=cfg.max_tokens,
        overlap_tokens=cfg.overlap_tokens,
        chunks=[
            ChunkOut(
                chunk_index=c.index, heading=c.heading, text=c.text, token_estimate=c.token_estimate
            )
            for c in chunks
        ],
    )


@router.post("/search", response_model=RagTrace)
async def rag_search(payload: RagSearchIn, retriever: RetrieverDep) -> RagTrace:
    """Stages 2-4: embed query, vector search, build cited context. Returns a full trace."""
    s = get_settings()
    return await retriever.search(
        payload.query,
        top_k=payload.top_k or s.rag_top_k,
        min_score=payload.min_score if payload.min_score is not None else s.rag_min_score,
        filters=SearchFilters(product_id=payload.product_id, doc_type=payload.doc_type),
        context_max_tokens=s.rag_context_max_tokens,
    )
