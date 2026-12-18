"""Pure statistics over a daily price series (no I/O)."""

from decimal import ROUND_HALF_UP, Decimal

from app.schemas.prices import DailyPrice, PriceStats


def compute_stats(daily: list[DailyPrice]) -> PriceStats:
    if not daily:
        raise ValueError("empty series")
    ordered = sorted(daily, key=lambda p: p.day)
    first, last = ordered[0], ordered[-1]
    lowest = min(ordered, key=lambda p: (p.min_price, p.day))
    highest = max(ordered, key=lambda p: (p.min_price, -p.day.toordinal()))
    change = last.min_price - first.min_price
    change_pct = (change / first.min_price * 100).quantize(Decimal("0.01"), ROUND_HALF_UP)
    return PriceStats(
        period_start=first.day,
        period_end=last.day,
        start_price=first.min_price,
        end_price=last.min_price,
        min_price=lowest.min_price,
        min_price_day=lowest.day,
        max_price=highest.min_price,
        max_price_day=highest.day,
        change_abs=change,
        change_pct=float(change_pct),
    )


def price_per_point(price: Decimal, score: float) -> Decimal:
    return (price / Decimal(str(score))).quantize(Decimal("0.01"), ROUND_HALF_UP)
