"""Load synthetic demo data: `python -m app.seed [--days 180] [--seed 42]`.

Idempotent: wipes stores/products/price_points and reloads them.
"""

import argparse
import asyncio
import logging
from datetime import date

from sqlalchemy import insert, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import setup_logging
from app.db.models import PricePoint, Product, Store
from app.db.session import dispose_engine, get_sessionmaker
from app.seed.catalog import CATALOG, STORES
from app.seed.generator import generate_prices

log = logging.getLogger("seed")


async def load(session: AsyncSession, *, days: int, seed: int, end_date: date) -> int:
    await session.execute(text("TRUNCATE price_points, products, stores RESTART IDENTITY CASCADE"))

    await session.execute(insert(Store), [{"name": n, "website": w} for n, w in STORES])
    await session.execute(
        insert(Product),
        [
            {
                "sku": item.sku,
                "name": item.name,
                "brand": item.brand,
                "category": item.category,
                "performance_score": item.performance_score,
                "specs": item.specs,
            }
            for item in CATALOG
        ],
    )
    store_ids = dict((await session.execute(select(Store.name, Store.id))).all())
    product_ids = dict((await session.execute(select(Product.sku, Product.id))).all())

    prices = generate_prices(end_date=end_date, days=days, seed=seed)
    rows = [
        {
            "product_id": product_ids[p.sku],
            "store_id": store_ids[p.store],
            "price": p.price,
            "observed_on": p.observed_on,
            "in_stock": p.in_stock,
        }
        for p in prices
    ]
    for i in range(0, len(rows), 5000):
        await session.execute(insert(PricePoint), rows[i : i + 5000])
    await session.commit()
    return len(rows)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Load synthetic demo data")
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_logging()
    try:
        async with get_sessionmaker()() as session:
            n = await load(session, days=args.days, seed=args.seed, end_date=date.today())
        log.info("Loaded %d stores, %d products, %d price points", len(STORES), len(CATALOG), n)
    finally:
        await dispose_engine()


if __name__ == "__main__":
    asyncio.run(main())
