"""Price analytics use cases. Phase 3 exposes these same methods to the LLM as tools."""

from datetime import date, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.analytics.stats import compute_stats, price_per_point
from app.cache.redis_cache import Cache
from app.core.errors import NoPriceDataError, NotFoundError
from app.repositories.prices import PriceRepository
from app.repositories.products import ProductRepository
from app.schemas.analytics import BestValueItem, BestValueResult, PriceDrop, PriceDropsResult
from app.schemas.prices import DailyPrice, PriceHistory, StorePrice, StoreSeries
from app.schemas.products import ProductOut


class AnalyticsService:
    def __init__(self, session: AsyncSession, cache: Cache):
        self.products = ProductRepository(session)
        self.prices = PriceRepository(session)
        self.cache = cache

    async def resolve_as_of(self, as_of: date | None) -> date:
        """Windows are anchored at the latest data day, so 'last 30 days' works on any dataset."""
        if as_of is not None:
            return as_of
        latest = await self.prices.latest_day()
        if latest is None:
            raise NoPriceDataError("No price data loaded")
        return latest

    async def price_history(
        self, product_id: int, days: int, as_of: date | None = None
    ) -> PriceHistory:
        product = await self.products.get(product_id)
        if product is None:
            raise NotFoundError(f"Product {product_id} not found")
        end = await self.resolve_as_of(as_of)
        start = end - timedelta(days=days - 1)

        key = await self.cache.key("history", product_id=product_id, start=start, end=end)
        if (cached := await self.cache.get_json(key)) is not None:
            return PriceHistory.model_validate(cached)

        daily = [
            DailyPrice(**row) for row in await self.prices.daily_series(product_id, start, end)
        ]
        if not daily:
            raise NoPriceDataError(f"No prices for product {product_id} in {start}..{end}")

        series: dict[str, list[StorePrice]] = {}
        for row in await self.prices.store_series(product_id, start, end):
            series.setdefault(row["store"], []).append(
                StorePrice(day=row["day"], price=row["price"], in_stock=row["in_stock"])
            )

        result = PriceHistory(
            product=ProductOut.model_validate(product),
            stats=compute_stats(daily),
            daily=daily,
            by_store=[StoreSeries(store=s, points=p) for s, p in series.items()],
        )
        await self.cache.set_json(key, result.model_dump(mode="json"))
        return result

    async def price_drops(
        self,
        *,
        min_drop_pct: float,
        days: int,
        category: str | None = None,
        limit: int = 20,
        as_of: date | None = None,
    ) -> PriceDropsResult:
        end = await self.resolve_as_of(as_of)
        start = end - timedelta(days=days - 1)
        key = await self.cache.key(
            "drops", pct=min_drop_pct, start=start, end=end, cat=category, limit=limit
        )
        if (cached := await self.cache.get_json(key)) is not None:
            return PriceDropsResult.model_validate(cached)

        rows = await self.prices.price_drops(
            start=start, end=end, min_drop_pct=min_drop_pct, category=category, limit=limit
        )
        result = PriceDropsResult(
            as_of=end,
            days=days,
            min_drop_pct=min_drop_pct,
            category=category,
            items=[
                PriceDrop(
                    product=ProductOut.model_validate(product),
                    baseline_day=b_day,
                    baseline_price=b_price,
                    current_day=c_day,
                    current_price=c_price,
                    drop_abs=b_price - c_price,
                    drop_pct=round(pct, 2),
                )
                for product, b_day, b_price, c_day, c_price, pct in rows
            ],
        )
        await self.cache.set_json(key, result.model_dump(mode="json"))
        return result

    async def best_value(
        self, *, category: str, limit: int = 10, as_of: date | None = None
    ) -> BestValueResult:
        end = await self.resolve_as_of(as_of)
        key = await self.cache.key("best_value", cat=category, end=end, limit=limit)
        if (cached := await self.cache.get_json(key)) is not None:
            return BestValueResult.model_validate(cached)

        rows = await self.prices.current_prices(as_of=end, lookback_days=7, category=category)
        scored = [
            (product, price, price_per_point(price, product.performance_score))
            for product, price in rows
            if product.performance_score
        ]
        scored.sort(key=lambda t: t[2])
        result = BestValueResult(
            as_of=end,
            category=category,
            items=[
                BestValueItem(
                    rank=i,
                    product=ProductOut.model_validate(product),
                    current_price=price,
                    performance_score=product.performance_score,
                    price_per_point=ppp,
                )
                for i, (product, price, ppp) in enumerate(scored[:limit], start=1)
            ],
        )
        await self.cache.set_json(key, result.model_dump(mode="json"))
        return result
