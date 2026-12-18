"""Deterministic synthetic price history generator (pure: no DB, easy to unit-test)."""

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from app.seed.catalog import CATALOG, STORES, CatalogItem, Scenario


@dataclass(frozen=True)
class GeneratedPrice:
    sku: str
    store: str
    observed_on: date
    price: Decimal
    in_stock: bool


def scenario_multiplier(scenario: Scenario, day_index: int, total_days: int) -> float:
    """Trend factor applied to the base price on day `day_index` (0 = oldest)."""
    progress = day_index / max(total_days - 1, 1)
    days_left = total_days - 1 - day_index
    match scenario:
        case "stable":
            return 1.0
        case "gradual_decline":
            return 1.0 - 0.15 * progress
        case "launch_decline":
            return 1.0 - 0.12 * progress
        case "recent_drop":
            return 0.80 if days_left < 21 else 1.0
        case "price_hike":
            return 1.10 if days_left < 30 else 1.0


def _round_kzt(value: float) -> Decimal:
    # Retail-looking prices: round to 10 tenge.
    return Decimal(round(value / 10.0) * 10)


def generate_prices(
    *,
    end_date: date,
    days: int = 180,
    seed: int = 42,
    catalog: list[CatalogItem] = CATALOG,
) -> list[GeneratedPrice]:
    rng = random.Random(seed)
    store_names = [name for name, _ in STORES]
    start = end_date - timedelta(days=days - 1)
    result: list[GeneratedPrice] = []

    for item in catalog:
        # Each product is sold in 2-3 stores, each with its own markup.
        carried = rng.sample(store_names, k=rng.choice([2, 3]))
        markups = {store: rng.uniform(-0.03, 0.04) for store in carried}
        for day_index in range(days):
            day = start + timedelta(days=day_index)
            trend = scenario_multiplier(item.scenario, day_index, days)
            for store in carried:
                noise = rng.uniform(-0.012, 0.012)
                price = item.base_price * trend * (1 + markups[store] + noise)
                result.append(
                    GeneratedPrice(
                        sku=item.sku,
                        store=store,
                        observed_on=day,
                        price=_round_kzt(price),
                        in_stock=rng.random() > 0.03,
                    )
                )
    return result
