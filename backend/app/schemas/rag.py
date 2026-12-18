from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocType = Literal["review", "spec", "market_note", "store_policy", "other"]


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=200_000, description="Markdown or plain text")
    doc_type: DocType = "other"
    product_sku: str | None = None
    source: str | None = Field(None, max_length=512)


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    doc_type: str
    product_id: int | None
    source: str | None
    status: str
    error: str | None
    chunk_count: int
    embedding_model: str | None
    created_at: datetime
    indexed_at: datetime | None


class DocumentCreated(BaseModel):
    document: DocumentOut
    duplicate: bool = Field(description="Same content already exists; nothing re-indexed")


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_index: int
    heading: str | None
    text: str
    token_estimate: int


class DocumentDetail(DocumentOut):
    content: str
    chunks: list[ChunkOut]


class ChunkPreviewIn(BaseModel):
    content: str = Field(min_length=1, max_length=200_000)
    max_tokens: int | None = Field(None, ge=50, le=2000)
    overlap_tokens: int | None = Field(None, ge=0, le=500)


class ChunkPreviewOut(BaseModel):
    max_tokens: int
    overlap_tokens: int
    chunks: list[ChunkOut]


class RagSearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=50)
    min_score: float | None = Field(None, ge=-1, le=1)
    product_id: int | None = None
    doc_type: DocType | None = None


class RagHit(BaseModel):
    rank: int
    score: float = Field(description="Cosine similarity, 1 = identical direction")
    chunk_id: int
    chunk_index: int
    document_id: int
    document_title: str
    doc_type: str
    product_id: int | None
    heading: str | None
    text: str


class ContextSource(BaseModel):
    sid: str = Field(description="Citation id used inside the context, e.g. S1")
    chunk_id: int
    document_id: int
    document_title: str
    heading: str | None
    score: float


class ContextBundle(BaseModel):
    text: str
    sources: list[ContextSource]
    token_estimate: int
    dropped_for_budget: int


class RagTrace(BaseModel):
    """Every stage of retrieval, for debugging and demonstration."""

    query: str
    embedding_model: str
    top_k: int
    min_score: float
    filters: dict
    query_embedding_preview: list[float] = Field(description="First 8 dims of the query vector")
    query_embedding_cached: bool
    candidates: int = Field(description="Nearest chunks returned by pgvector before min_score")
    hits: list[RagHit]
    context: ContextBundle
    timings_ms: dict[str, float]
