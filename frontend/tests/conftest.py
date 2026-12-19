import pytest


def _product(pid: int, name: str, category: str = "smartphone") -> dict:
    return {
        "id": pid,
        "sku": f"SKU-{pid}",
        "name": name,
        "brand": "X",
        "category": category,
        "performance_score": 90.0,
        "specs": {},
    }


@pytest.fixture
def history_rest() -> dict:
    """GET /products/{id}/prices: Decimal fields arrive as strings."""
    return {
        "product": _product(1, "iPhone 18"),
        "currency": "KZT",
        "stats": {
            "period_start": "2026-09-01",
            "period_end": "2026-09-03",
            "start_price": "500000.00",
            "end_price": "480000.00",
            "min_price": "480000.00",
            "min_price_day": "2026-09-03",
            "max_price": "500000.00",
            "max_price_day": "2026-09-01",
            "change_abs": "-20000.00",
            "change_pct": -4.0,
        },
        "daily": [
            {"day": "2026-09-01", "min_price": "500000.00", "avg_price": "505000.00", "offers": 2},
            {"day": "2026-09-02", "min_price": "490000.00", "avg_price": "495000.00", "offers": 2},
            {"day": "2026-09-03", "min_price": "480000.00", "avg_price": "480000.00", "offers": 1},
        ],
        "by_store": [
            {
                "store": "Steppe Electronics",
                "points": [
                    {"day": "2026-09-01", "price": "510000.00", "in_stock": True},
                    {"day": "2026-09-02", "price": "500000.00", "in_stock": True},
                    {"day": "2026-09-03", "price": "499000.00", "in_stock": False},
                ],
            },
            {
                "store": "AlmaTech",
                "points": [
                    {"day": "2026-09-01", "price": "500000.00", "in_stock": True},
                    {"day": "2026-09-02", "price": "490000.00", "in_stock": True},
                    {"day": "2026-09-03", "price": "480000.00", "in_stock": True},
                ],
            },
        ],
    }


@pytest.fixture
def drops_result() -> dict:
    return {
        "as_of": "2026-09-03",
        "days": 30,
        "min_drop_pct": 10,
        "category": None,
        "items": [
            {
                "product": _product(2, "Galaxy S26"),
                "baseline_day": "2026-08-04",
                "baseline_price": 600000,
                "current_day": "2026-09-03",
                "current_price": 480000,
                "drop_abs": 120000,
                "drop_pct": 20.0,
            },
            {
                "product": _product(3, "Pixel 11"),
                "baseline_day": "2026-08-04",
                "baseline_price": 400000,
                "current_day": "2026-09-03",
                "current_price": 350000,
                "drop_abs": 50000,
                "drop_pct": 12.5,
            },
        ],
    }


@pytest.fixture
def best_value_result() -> dict:
    return {
        "as_of": "2026-09-03",
        "category": "smartphone",
        "items": [
            {
                "rank": 1,
                "product": _product(3, "Pixel 11"),
                "current_price": "350000.00",
                "performance_score": 88.0,
                "price_per_point": "3977.27",
            },
            {
                "rank": 2,
                "product": _product(1, "iPhone 18"),
                "current_price": "480000.00",
                "performance_score": 95.0,
                "price_per_point": "5052.63",
            },
        ],
    }


@pytest.fixture
def ask_response(history_rest, drops_result) -> dict:
    return {
        "question": "Как изменилась цена?",
        "answer": "Цена снизилась на 4% [Q1].",
        "intent": "price_history",
        "confidence": "high",
        "limitations": "",
        "product_ids": [1],
        "citations": [
            {
                "id": "Q1",
                "kind": "sql",
                "tool": "get_price_history",
                "args": {"product_id": 1},
                "summary": "iPhone 18: 90 дн.",
                "supports": "изменение",
                "text": None,
            },
            {
                "id": "Q2",
                "kind": "sql",
                "tool": "find_price_drops",
                "args": {},
                "summary": "2 товара",
                "supports": None,
                "text": None,
            },
            {
                "id": "D1",
                "kind": "document",
                "tool": "search_documents",
                "args": {},
                "summary": "обзор",
                "supports": None,
                "text": "текст",
            },
        ],
        "grounding": {
            "passed": True,
            "numbers_checked": 1,
            "unsupported_numbers": [],
            "unknown_citations": [],
            "uncited": False,
        },
        "data": {"Q1": history_rest, "Q2": drops_result},
        "cached": False,
        "latency_ms": 2100.0,
        "usage": {"input_tokens": 100, "output_tokens": 50},
        "trace": {
            "model": "claude-opus-5-5",
            "llm_calls": [
                {
                    "round": 1,
                    "stop_reason": "tool_use",
                    "input_tokens": 60,
                    "output_tokens": 20,
                    "cache_read_tokens": 0,
                    "duration_ms": 1000.0,
                },
                {
                    "round": 2,
                    "stop_reason": "end_turn",
                    "input_tokens": 40,
                    "output_tokens": 30,
                    "cache_read_tokens": 40,
                    "duration_ms": 900.0,
                },
            ],
            "tool_calls": [
                {
                    "round": 1,
                    "name": "get_price_history",
                    "input": {"product_id": 1, "days": 90},
                    "is_error": False,
                    "duration_ms": 30.0,
                    "output": {},
                },
                {
                    "round": 1,
                    "name": "search_documents",
                    "input": {"query": "iPhone"},
                    "is_error": True,
                    "duration_ms": 20.0,
                    "output": {},
                },
            ],
            "grounding_retries": 0,
        },
    }
