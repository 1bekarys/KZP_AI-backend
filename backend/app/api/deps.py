from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.analytics.service import AnalyticsService
from app.cache.redis_cache import Cache
from app.db.session import get_session

SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_cache(request: Request) -> Cache:
    return request.app.state.cache


CacheDep = Annotated[Cache, Depends(get_cache)]


def get_analytics(session: SessionDep, cache: CacheDep) -> AnalyticsService:
    return AnalyticsService(session, cache)


AnalyticsDep = Annotated[AnalyticsService, Depends(get_analytics)]
