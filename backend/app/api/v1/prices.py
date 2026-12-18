from datetime import date

from fastapi import APIRouter, Query, status

from app.api.deps import AnalyticsDep, CacheDep, SessionDep
from app.ingestion.prices import ingest_prices
from app.schemas.prices import PriceHistory, PriceIngestIn, PriceIngestOut

router = APIRouter(tags=["prices"])


@router.get("/products/{product_id}/prices", response_model=PriceHistory)
async def price_history(
    product_id: int,
    analytics: AnalyticsDep,
    days: int = Query(90, ge=1, le=730),
    as_of: date | None = Query(None, description="Window end; defaults to latest data day"),
) -> PriceHistory:
    return await analytics.price_history(product_id, days=days, as_of=as_of)


@router.post("/prices", response_model=PriceIngestOut, status_code=status.HTTP_200_OK)
async def upsert_prices(
    payload: PriceIngestIn, session: SessionDep, cache: CacheDep
) -> PriceIngestOut:
    return await ingest_prices(session, cache, payload)
