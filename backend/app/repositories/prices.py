"""All numeric price analytics are computed by PostgreSQL here, never by the LLM or RAG."""

from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import CTE, and_, func, literal_column, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PricePoint, Product, Store


class PriceRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def latest_day(self) -> date | None:
        return await self.session.scalar(select(func.max(PricePoint.observed_on)))

    @staticmethod
    def _daily_min_cte(start: date, end: date, product_id: int | None = None) -> CTE:
        """Per product per day: cheapest in-stock offer across stores."""
        stmt = (
            select(
                PricePoint.product_id,
                PricePoint.observed_on.label("day"),
                func.min(PricePoint.price).label("min_price"),
                func.round(func.avg(PricePoint.price), 2).label("avg_price"),
                func.count().label("offers"),
            )
            .where(PricePoint.in_stock.is_(True), PricePoint.observed_on.between(start, end))
            .group_by(PricePoint.product_id, PricePoint.observed_on)
        )
        if product_id is not None:
            stmt = stmt.where(PricePoint.product_id == product_id)
        return stmt.cte("daily")

    async def daily_series(self, product_id: int, start: date, end: date) -> list[dict[str, Any]]:
        daily = self._daily_min_cte(start, end, product_id)
        rows = await self.session.execute(
            select(daily.c.day, daily.c.min_price, daily.c.avg_price, daily.c.offers).order_by(
                daily.c.day
            )
        )
        return [dict(r._mapping) for r in rows]

    async def store_series(self, product_id: int, start: date, end: date) -> list[dict[str, Any]]:
        rows = await self.session.execute(
            select(
                Store.name.label("store"),
                PricePoint.observed_on.label("day"),
                PricePoint.price,
                PricePoint.in_stock,
            )
            .join(Store, Store.id == PricePoint.store_id)
            .where(PricePoint.product_id == product_id, PricePoint.observed_on.between(start, end))
            .order_by(Store.name, PricePoint.observed_on)
        )
        return [dict(r._mapping) for r in rows]

    async def price_drops(
        self, *, start: date, end: date, min_drop_pct: float, category: str | None, limit: int
    ) -> list[tuple[Product, date, Decimal, date, Decimal, float]]:
        """Compare the cheapest price on the first vs the last observed day of the window."""
        daily = self._daily_min_cte(start, end)
        ranked = select(
            daily.c.product_id,
            daily.c.day,
            daily.c.min_price,
            func.row_number()
            .over(partition_by=daily.c.product_id, order_by=daily.c.day.asc())
            .label("rn_first"),
            func.row_number()
            .over(partition_by=daily.c.product_id, order_by=daily.c.day.desc())
            .label("rn_last"),
        ).cte("ranked")
        first = ranked.alias("first")
        last = ranked.alias("last")
        drop_pct = ((first.c.min_price - last.c.min_price) / first.c.min_price * 100).label(
            "drop_pct"
        )
        stmt = (
            select(
                Product,
                first.c.day.label("baseline_day"),
                first.c.min_price.label("baseline_price"),
                last.c.day.label("current_day"),
                last.c.min_price.label("current_price"),
                drop_pct,
            )
            .join(first, and_(first.c.product_id == Product.id, first.c.rn_first == 1))
            .join(last, and_(last.c.product_id == Product.id, last.c.rn_last == 1))
            .where(first.c.day < last.c.day)
            .where(drop_pct >= min_drop_pct)
            .order_by(literal_column("drop_pct").desc())
            .limit(limit)
        )
        if category:
            stmt = stmt.where(Product.category == category)
        rows = await self.session.execute(stmt)
        return [
            (
                r.Product,
                r.baseline_day,
                r.baseline_price,
                r.current_day,
                r.current_price,
                float(r.drop_pct),
            )
            for r in rows
        ]

    async def current_prices(
        self, *, as_of: date, lookback_days: int, category: str | None
    ) -> list[tuple[Product, Decimal]]:
        """Cheapest in-stock price on the latest observed day (within lookback) per product."""
        start = date.fromordinal(as_of.toordinal() - lookback_days + 1)
        daily = self._daily_min_cte(start, as_of)
        latest = select(
            daily.c.product_id,
            daily.c.min_price,
            func.row_number()
            .over(partition_by=daily.c.product_id, order_by=daily.c.day.desc())
            .label("rn"),
        ).cte("latest")
        stmt = select(Product, latest.c.min_price).join(
            latest, and_(latest.c.product_id == Product.id, latest.c.rn == 1)
        )
        if category:
            stmt = stmt.where(Product.category == category)
        rows = await self.session.execute(stmt)
        return [(r.Product, r.min_price) for r in rows]

    async def upsert_observations(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        stmt = pg_insert(PricePoint).values(rows)
        stmt = stmt.on_conflict_do_update(
            constraint="uq_price_point_day",
            set_={"price": stmt.excluded.price, "in_stock": stmt.excluded.in_stock},
        )
        await self.session.execute(stmt)
        return len(rows)

    async def store_ids(self, names: list[str]) -> dict[str, int]:
        rows = await self.session.execute(select(Store.name, Store.id).where(Store.name.in_(names)))
        return dict(rows.all())
