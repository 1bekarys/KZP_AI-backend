from decimal import Decimal

import pytest

from tests.integration.conftest import SEED_END

RECENT_DROP_SKUS = {
    "PH-APL-17-128",
    "PH-SMS-S26-256",
    "PH-OPL-14-256",
    "NB-LNV-X1C14",
    "TV-SMS-QN90F-55",
    "HP-SNY-XM6",
}


async def _product_id(client, query: str) -> int:
    resp = await client.get("/api/v1/products", params={"q": query})
    return resp.json()["items"][0]["id"]


async def test_readiness(client):
    resp = await client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "checks": {"database": "ok", "cache": "disabled"}}


async def test_search_all_tokens_and_shortest_first(client):
    resp = await client.get("/api/v1/products", params={"q": "iphone 18"})
    body = resp.json()
    assert body["total"] == 2
    assert [p["name"] for p in body["items"]] == [
        "Apple iPhone 18 128GB",
        "Apple iPhone 18 Pro 256GB",
    ]


async def test_search_escapes_like_wildcards(client):
    resp = await client.get("/api/v1/products", params={"q": "%"})
    assert resp.json()["total"] == 0


async def test_unknown_product_is_404(client):
    assert (await client.get("/api/v1/products/999999")).status_code == 404
    assert (await client.get("/api/v1/products/999999/prices")).status_code == 404


async def test_price_history_iphone18_declines(client):
    pid = await _product_id(client, "iphone 18 128")
    resp = await client.get(f"/api/v1/products/{pid}/prices", params={"days": 90})
    assert resp.status_code == 200
    body = resp.json()
    stats = body["stats"]
    assert stats["period_end"] == SEED_END.isoformat()
    assert len(body["daily"]) == 90
    assert stats["change_pct"] < -5  # launch_decline scenario
    assert Decimal(stats["min_price"]) <= Decimal(stats["end_price"])
    assert len(body["by_store"]) in (2, 3)


async def test_price_drops_finds_exactly_recent_drops(client):
    resp = await client.get(
        "/api/v1/analytics/price-drops", params={"min_drop_pct": 10, "days": 30}
    )
    body = resp.json()
    assert body["as_of"] == SEED_END.isoformat()
    assert {i["product"]["sku"] for i in body["items"]} == RECENT_DROP_SKUS
    pcts = [i["drop_pct"] for i in body["items"]]
    assert pcts == sorted(pcts, reverse=True)
    assert all(15 <= p <= 25 for p in pcts)


async def test_price_drops_category_filter(client):
    resp = await client.get(
        "/api/v1/analytics/price-drops",
        params={"min_drop_pct": 10, "days": 30, "category": "laptop"},
    )
    assert [i["product"]["sku"] for i in resp.json()["items"]] == ["NB-LNV-X1C14"]


async def test_drop_matches_history_stats(client):
    """Two endpoints, two SQL paths: the numbers must agree."""
    drops = (
        await client.get("/api/v1/analytics/price-drops", params={"min_drop_pct": 10, "days": 30})
    ).json()["items"]
    item = drops[0]
    history = (
        await client.get(f"/api/v1/products/{item['product']['id']}/prices", params={"days": 30})
    ).json()
    assert Decimal(history["stats"]["start_price"]) == Decimal(item["baseline_price"])
    assert Decimal(history["stats"]["end_price"]) == Decimal(item["current_price"])
    assert history["stats"]["change_pct"] == pytest.approx(-item["drop_pct"], abs=0.01)


async def test_best_value_ranking(client):
    resp = await client.get("/api/v1/analytics/best-value", params={"category": "smartphone"})
    items = resp.json()["items"]
    assert len(items) == 10
    ppp = [Decimal(i["price_per_point"]) for i in items]
    assert ppp == sorted(ppp)
    for i in items:
        expected = Decimal(i["current_price"]) / Decimal(str(i["performance_score"]))
        assert Decimal(i["price_per_point"]) == expected.quantize(Decimal("0.01"))


async def test_ingest_upserts_and_reports_unknowns(client):
    pid = await _product_id(client, "JBL")
    history = (await client.get(f"/api/v1/products/{pid}/prices", params={"days": 1})).json()
    store = history["by_store"][0]["store"]

    resp = await client.post(
        "/api/v1/prices",
        json={
            "observations": [
                {
                    "sku": "HP-JBL-770NC",
                    "store": store,
                    "observed_on": SEED_END.isoformat(),
                    "price": "1000.00",
                },
                {"sku": "NOPE", "store": store, "observed_on": SEED_END.isoformat(), "price": "1"},
                {
                    "sku": "HP-JBL-770NC",
                    "store": "Unknown Shop",
                    "observed_on": SEED_END.isoformat(),
                    "price": "1",
                },
            ]
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "upserted": 1,
        "unknown_skus": ["NOPE"],
        "unknown_stores": ["Unknown Shop"],
    }

    history = (await client.get(f"/api/v1/products/{pid}/prices", params={"days": 1})).json()
    assert Decimal(history["stats"]["end_price"]) == Decimal("1000.00")


async def test_validation_rejects_bad_params(client):
    assert (
        await client.get("/api/v1/analytics/price-drops", params={"days": 1})
    ).status_code == 422
    resp = await client.post("/api/v1/prices", json={"observations": []})
    assert resp.status_code == 422
