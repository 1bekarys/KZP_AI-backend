from collections.abc import Sequence

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Product


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get(self, product_id: int) -> Product | None:
        return await self.session.get(Product, product_id)

    async def get_by_skus(self, skus: Sequence[str]) -> dict[str, int]:
        rows = await self.session.execute(
            select(Product.sku, Product.id).where(Product.sku.in_(skus))
        )
        return dict(rows.all())

    def _filtered(self, query: str | None, category: str | None, brand: str | None) -> Select:
        stmt = select(Product)
        if query:
            # Every token must match: "iphone 18" -> name ILIKE %iphone% AND name ILIKE %18%
            for token in query.split():
                stmt = stmt.where(Product.name.ilike(f"%{_escape_like(token)}%", escape="\\"))
        if category:
            stmt = stmt.where(Product.category == category)
        if brand:
            stmt = stmt.where(func.lower(Product.brand) == brand.lower())
        return stmt

    async def search(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        brand: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Product], int]:
        base = self._filtered(query, category, brand)
        total = await self.session.scalar(select(func.count()).select_from(base.subquery()))
        # Shorter names first: "iPhone 18" ranks above "iPhone 18 Pro" for the query "iphone 18".
        rows = await self.session.scalars(
            base.order_by(func.length(Product.name), Product.name).limit(limit).offset(offset)
        )
        return list(rows.all()), int(total or 0)

    async def categories(self) -> list[str]:
        rows = await self.session.scalars(
            select(Product.category).distinct().order_by(Product.category)
        )
        return list(rows.all())
