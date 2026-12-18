from datetime import date

from fastapi import APIRouter, Query

from app.api.deps import AnalyticsDep
from app.schemas.analytics import BestValueResult, PriceDropsResult

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/price-drops", response_model=PriceDropsResult)
async def price_drops(
    analytics: AnalyticsDep,
    min_drop_pct: float = Query(10, gt=0, le=100),
    days: int = Query(30, ge=2, le=365),
    category: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    as_of: date | None = None,
) -> PriceDropsResult:
    return await analytics.price_drops(
        min_drop_pct=min_drop_pct, days=days, category=category, limit=limit, as_of=as_of
    )


@router.get("/best-value", response_model=BestValueResult)
async def best_value(
    analytics: AnalyticsDep,
    category: str = Query(..., examples=["smartphone"]),
    limit: int = Query(10, ge=1, le=50),
    as_of: date | None = None,
) -> BestValueResult:
    return await analytics.best_value(category=category, limit=limit, as_of=as_of)
