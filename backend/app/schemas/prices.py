from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field

from app.schemas.products import ProductOut


class DailyPrice(BaseModel):
    day: date
    min_price: Decimal
    avg_price: Decimal
    offers: int = Field(description="In-stock offers that day")


class StorePrice(BaseModel):
    day: date
    price: Decimal
    in_stock: bool


class StoreSeries(BaseModel):
    store: str
    points: list[StorePrice]


class PriceStats(BaseModel):
    period_start: date
    period_end: date
    start_price: Decimal
    end_price: Decimal
    min_price: Decimal
    min_price_day: date
    max_price: Decimal
    max_price_day: date
    change_abs: Decimal
    change_pct: float


class PriceHistory(BaseModel):
    product: ProductOut
    currency: str = "KZT"
    stats: PriceStats
    daily: list[DailyPrice]
    by_store: list[StoreSeries]


class PriceObservationIn(BaseModel):
    sku: str
    store: str
    observed_on: date
    price: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    in_stock: bool = True


class PriceIngestIn(BaseModel):
    observations: list[PriceObservationIn] = Field(min_length=1, max_length=5000)


class PriceIngestOut(BaseModel):
    upserted: int
    unknown_skus: list[str]
    unknown_stores: list[str]
