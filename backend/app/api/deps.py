from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.analytics.service import AnalyticsService
from app.cache.redis_cache import Cache
from app.db.session import get_session
from app.rag.embeddings import EmbeddingProvider
from app.rag.retriever import Retriever

SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_cache(request: Request) -> Cache:
    return request.app.state.cache


CacheDep = Annotated[Cache, Depends(get_cache)]


def get_analytics(session: SessionDep, cache: CacheDep) -> AnalyticsService:
    return AnalyticsService(session, cache)


AnalyticsDep = Annotated[AnalyticsService, Depends(get_analytics)]


def get_embedder(request: Request) -> EmbeddingProvider:
    return request.app.state.embedder


EmbedderDep = Annotated[EmbeddingProvider, Depends(get_embedder)]


def get_arq_pool(request: Request):
    return getattr(request.app.state, "arq_pool", None)


ArqPoolDep = Annotated[object | None, Depends(get_arq_pool)]


def get_retriever(session: SessionDep, embedder: EmbedderDep, cache: CacheDep) -> Retriever:
    return Retriever(session, embedder, cache)


RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
