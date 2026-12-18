from datetime import date
from decimal import Decimal

from pydantic import BaseModel

from app.schemas.products import ProductOut


class PriceDrop(BaseModel):
    product: ProductOut
    baseline_day: date
    baseline_price: Decimal
    current_day: date
    current_price: Decimal
    drop_abs: Decimal
    drop_pct: float


class PriceDropsResult(BaseModel):
    as_of: date
    days: int
    min_drop_pct: float
    category: str | None
    items: list[PriceDrop]


class BestValueItem(BaseModel):
    rank: int
    product: ProductOut
    current_price: Decimal
    performance_score: float
    price_per_point: Decimal  # KZT per performance point, lower is better


class BestValueResult(BaseModel):
    as_of: date
    category: str
    items: list[BestValueItem]
