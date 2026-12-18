"""Synthetic demo catalog.

Store names are fictional; prices and scores are generated and do not reflect any real retailer.
`scenario` drives the price curve so the demo always has products to find
(recent drops, slow declines, price hikes).
"""

from dataclasses import dataclass, field
from typing import Literal

Scenario = Literal["stable", "gradual_decline", "launch_decline", "recent_drop", "price_hike"]


@dataclass(frozen=True)
class CatalogItem:
    sku: str
    name: str
    brand: str
    category: str
    base_price: int  # KZT
    performance_score: float
    scenario: Scenario
    specs: dict = field(default_factory=dict)


STORES: list[tuple[str, str]] = [
    ("AlmaTech", "https://almatech.example"),
    ("Saryarka Digital", "https://saryarka-digital.example"),
    ("Steppe Electronics", "https://steppe-electronics.example"),
]

CATALOG: list[CatalogItem] = [
    # --- smartphones ---
    CatalogItem(
        "PH-APL-18-128",
        "Apple iPhone 18 128GB",
        "Apple",
        "smartphone",
        650_000,
        92,
        "launch_decline",
        {"ram_gb": 8, "storage_gb": 128, "screen_in": 6.3},
    ),
    CatalogItem(
        "PH-APL-18P-256",
        "Apple iPhone 18 Pro 256GB",
        "Apple",
        "smartphone",
        850_000,
        97,
        "stable",
        {"ram_gb": 12, "storage_gb": 256, "screen_in": 6.3},
    ),
    CatalogItem(
        "PH-APL-17-128",
        "Apple iPhone 17 128GB",
        "Apple",
        "smartphone",
        480_000,
        85,
        "recent_drop",
        {"ram_gb": 8, "storage_gb": 128, "screen_in": 6.3},
    ),
    CatalogItem(
        "PH-SMS-S26-256",
        "Samsung Galaxy S26 256GB",
        "Samsung",
        "smartphone",
        560_000,
        91,
        "recent_drop",
        {"ram_gb": 12, "storage_gb": 256, "screen_in": 6.2},
    ),
    CatalogItem(
        "PH-SMS-A57-128",
        "Samsung Galaxy A57 128GB",
        "Samsung",
        "smartphone",
        210_000,
        62,
        "stable",
        {"ram_gb": 8, "storage_gb": 128, "screen_in": 6.7},
    ),
    CatalogItem(
        "PH-XMI-16-256",
        "Xiaomi 16 256GB",
        "Xiaomi",
        "smartphone",
        380_000,
        88,
        "gradual_decline",
        {"ram_gb": 12, "storage_gb": 256, "screen_in": 6.4},
    ),
    CatalogItem(
        "PH-XMI-RN15P",
        "Xiaomi Redmi Note 15 Pro 256GB",
        "Xiaomi",
        "smartphone",
        150_000,
        58,
        "stable",
        {"ram_gb": 8, "storage_gb": 256, "screen_in": 6.7},
    ),
    CatalogItem(
        "PH-GGL-P10-128",
        "Google Pixel 10 128GB",
        "Google",
        "smartphone",
        420_000,
        84,
        "price_hike",
        {"ram_gb": 12, "storage_gb": 128, "screen_in": 6.3},
    ),
    CatalogItem(
        "PH-OPL-14-256",
        "OnePlus 14 256GB",
        "OnePlus",
        "smartphone",
        400_000,
        89,
        "recent_drop",
        {"ram_gb": 16, "storage_gb": 256, "screen_in": 6.8},
    ),
    CatalogItem(
        "PH-HNR-400-256",
        "Honor 400 256GB",
        "Honor",
        "smartphone",
        230_000,
        66,
        "stable",
        {"ram_gb": 12, "storage_gb": 256, "screen_in": 6.7},
    ),
    # --- laptops ---
    CatalogItem(
        "NB-APL-MBA15-M5",
        "Apple MacBook Air 15 M5",
        "Apple",
        "laptop",
        780_000,
        88,
        "stable",
        {"ram_gb": 16, "storage_gb": 512, "screen_in": 15.3},
    ),
    CatalogItem(
        "NB-LNV-X1C14",
        "Lenovo ThinkPad X1 Carbon Gen 14",
        "Lenovo",
        "laptop",
        900_000,
        85,
        "recent_drop",
        {"ram_gb": 32, "storage_gb": 1024, "screen_in": 14},
    ),
    CatalogItem(
        "NB-ASU-ZB14",
        "ASUS Zenbook 14 OLED",
        "ASUS",
        "laptop",
        520_000,
        78,
        "gradual_decline",
        {"ram_gb": 16, "storage_gb": 1024, "screen_in": 14},
    ),
    CatalogItem(
        "NB-HP-PAV15",
        "HP Pavilion 15",
        "HP",
        "laptop",
        330_000,
        55,
        "stable",
        {"ram_gb": 16, "storage_gb": 512, "screen_in": 15.6},
    ),
    CatalogItem(
        "NB-ACR-SG14",
        "Acer Swift Go 14",
        "Acer",
        "laptop",
        410_000,
        70,
        "price_hike",
        {"ram_gb": 16, "storage_gb": 512, "screen_in": 14},
    ),
    # --- TVs ---
    CatalogItem(
        "TV-SMS-QN90F-55",
        'Samsung 55" Neo QLED QN90F',
        "Samsung",
        "tv",
        700_000,
        90,
        "recent_drop",
        {"screen_in": 55, "panel": "Mini LED", "hz": 144},
    ),
    CatalogItem(
        "TV-LG-C5-55",
        "LG OLED55C5",
        "LG",
        "tv",
        750_000,
        94,
        "gradual_decline",
        {"screen_in": 55, "panel": "OLED", "hz": 144},
    ),
    CatalogItem(
        "TV-XMI-APRO-55",
        "Xiaomi TV A Pro 55",
        "Xiaomi",
        "tv",
        230_000,
        60,
        "stable",
        {"screen_in": 55, "panel": "QLED", "hz": 60},
    ),
    # --- headphones ---
    CatalogItem(
        "HP-SNY-XM6",
        "Sony WH-1000XM6",
        "Sony",
        "headphones",
        210_000,
        95,
        "recent_drop",
        {"type": "over-ear", "anc": True},
    ),
    CatalogItem(
        "HP-APL-APP3",
        "Apple AirPods Pro 3",
        "Apple",
        "headphones",
        140_000,
        90,
        "stable",
        {"type": "in-ear", "anc": True},
    ),
    CatalogItem(
        "HP-JBL-770NC",
        "JBL Tune 770NC",
        "JBL",
        "headphones",
        45_000,
        65,
        "stable",
        {"type": "over-ear", "anc": True},
    ),
]
