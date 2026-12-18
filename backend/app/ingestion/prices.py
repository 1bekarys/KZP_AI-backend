from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.redis_cache import Cache
from app.repositories.prices import PriceRepository
from app.repositories.products import ProductRepository
from app.schemas.prices import PriceIngestIn, PriceIngestOut


async def ingest_prices(
    session: AsyncSession, cache: Cache, payload: PriceIngestIn
) -> PriceIngestOut:
    """Upsert price observations (idempotent per product/store/day) and invalidate cache."""
    obs = payload.observations
    product_ids = await ProductRepository(session).get_by_skus(sorted({o.sku for o in obs}))
    prices = PriceRepository(session)
    store_ids = await prices.store_ids(sorted({o.store for o in obs}))

    # Last write wins for duplicates inside one batch (Postgres rejects them in a single upsert).
    rows: dict[tuple[int, int, object], dict] = {}
    for o in obs:
        if o.sku in product_ids and o.store in store_ids:
            pid, sid = product_ids[o.sku], store_ids[o.store]
            rows[(pid, sid, o.observed_on)] = {
                "product_id": pid,
                "store_id": sid,
                "observed_on": o.observed_on,
                "price": o.price,
                "in_stock": o.in_stock,
            }

    upserted = await prices.upsert_observations(list(rows.values()))
    await session.commit()
    if upserted:
        await cache.invalidate_all()

    return PriceIngestOut(
        upserted=upserted,
        unknown_skus=sorted({o.sku for o in obs} - product_ids.keys()),
        unknown_stores=sorted({o.store for o in obs} - store_ids.keys()),
    )
