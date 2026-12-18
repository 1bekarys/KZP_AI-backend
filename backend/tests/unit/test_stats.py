from datetime import date
from decimal import Decimal

import pytest

from app.analytics.stats import compute_stats, price_per_point
from app.schemas.prices import DailyPrice


def _p(day: int, price: int) -> DailyPrice:
    return DailyPrice(
        day=date(2026, 1, day), min_price=Decimal(price), avg_price=Decimal(price), offers=1
    )


def test_compute_stats_basic():
    stats = compute_stats([_p(3, 90), _p(1, 100), _p(2, 120), _p(4, 80)])
    assert stats.period_start == date(2026, 1, 1)
    assert stats.period_end == date(2026, 1, 4)
    assert stats.start_price == 100
    assert stats.end_price == 80
    assert stats.change_abs == -20
    assert stats.change_pct == -20.0
    assert (stats.min_price, stats.min_price_day) == (80, date(2026, 1, 4))
    assert (stats.max_price, stats.max_price_day) == (120, date(2026, 1, 2))


def test_compute_stats_ties_pick_earliest_day():
    stats = compute_stats([_p(1, 100), _p(2, 100), _p(3, 100)])
    assert stats.min_price_day == date(2026, 1, 1)
    assert stats.max_price_day == date(2026, 1, 1)
    assert stats.change_pct == 0.0


def test_compute_stats_empty_raises():
    with pytest.raises(ValueError):
        compute_stats([])


def test_price_per_point():
    assert price_per_point(Decimal("500000"), 92) == Decimal("5434.78")
