from datetime import date

import pytest

from app.seed.catalog import CATALOG
from app.seed.generator import generate_prices, scenario_multiplier

END = date(2026, 12, 1)


def test_generator_is_deterministic():
    a = generate_prices(end_date=END, days=30, seed=1)
    b = generate_prices(end_date=END, days=30, seed=1)
    assert a == b


def test_generator_covers_window_and_catalog():
    prices = generate_prices(end_date=END, days=30, seed=1)
    assert {p.sku for p in prices} == {item.sku for item in CATALOG}
    assert min(p.observed_on for p in prices) == date(2026, 11, 2)
    assert max(p.observed_on for p in prices) == END
    assert all(p.price > 0 for p in prices)


@pytest.mark.parametrize(
    ("scenario", "day", "expected"),
    [
        ("stable", 99, 1.0),
        ("gradual_decline", 0, 1.0),
        ("gradual_decline", 99, 0.85),
        ("recent_drop", 78, 1.0),  # 21 days left -> not yet
        ("recent_drop", 79, 0.80),
        ("price_hike", 69, 1.0),
        ("price_hike", 70, 1.10),
    ],
)
def test_scenario_multiplier(scenario, day, expected):
    assert scenario_multiplier(scenario, day, 100) == pytest.approx(expected)
