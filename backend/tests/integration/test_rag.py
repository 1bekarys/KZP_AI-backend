"""RAG pipeline against real pgvector, with the offline hashing embedder."""

SEED_DOCS = 8


async def _search(client, **payload) -> dict:
    resp = await client.post("/api/v1/rag/search", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


async def test_seed_documents_are_indexed(client):
    docs = (await client.get("/api/v1/documents", params={"limit": 100})).json()
    seeded = [d for d in docs if (d["source"] or "").startswith("seed/")]
    assert len(seeded) == SEED_DOCS
    assert all(d["status"] == "ready" and d["chunk_count"] > 0 for d in seeded)
    assert {d["embedding_model"] for d in seeded} == {"hashing-v1"}


async def test_search_finds_relevant_review_and_builds_context(client):
    trace = await _search(client, query="Почему iPhone 18 Pro дороже обычного iPhone 18?")
    top = trace["hits"][0]
    assert top["document_title"] == "Обзор Apple iPhone 18 Pro 256GB"
    assert trace["embedding_model"] == "hashing-v1"
    assert len(trace["query_embedding_preview"]) == 8
    assert set(trace["timings_ms"]) == {"embed_query", "vector_search", "build_context"}
    scores = [h["score"] for h in trace["hits"]]
    assert scores == sorted(scores, reverse=True)
    ctx = trace["context"]
    assert ctx["text"].startswith("[S1] Обзор Apple iPhone 18 Pro 256GB")
    assert ctx["sources"][0]["chunk_id"] == top["chunk_id"]


async def test_search_filters(client):
    # min_score=0: this test checks filtering, not the relevance threshold.
    trace = await _search(
        client, query="скидки и распродажи", doc_type="market_note", top_k=10, min_score=0
    )
    assert trace["hits"]
    assert {h["doc_type"] for h in trace["hits"]} == {"market_note"}

    products = (await client.get("/api/v1/products", params={"q": "WH-1000XM6"})).json()
    pid = products["items"][0]["id"]
    trace = await _search(client, query="шумоподавление", product_id=pid, top_k=10, min_score=0)
    assert trace["hits"]
    assert {h["product_id"] for h in trace["hits"]} == {pid}
    assert trace["filters"] == {"product_id": pid}


async def test_min_score_filters_out_noise(client):
    trace = await _search(client, query="квантовая хромодинамика", min_score=0.9)
    assert trace["candidates"] > 0
    assert trace["hits"] == []
    assert trace["context"]["sources"] == []


async def test_chunk_preview(client):
    resp = await client.post(
        "/api/v1/rag/chunk-preview",
        json={
            "content": "# A\n" + "Предложение про цену. " * 60,
            "max_tokens": 60,
            "overlap_tokens": 10,
        },
    )
    body = resp.json()
    assert body["max_tokens"] == 60
    assert len(body["chunks"]) > 1
    assert all(c["heading"] == "A" and c["token_estimate"] <= 60 for c in body["chunks"])


async def test_document_lifecycle(client):
    payload = {
        "title": "Тестовый документ про планшеты",
        "content": "# Планшеты\nУникальный планшет Зефир-9 подешевел из-за распродажи.",
        "doc_type": "market_note",
    }
    resp = await client.post("/api/v1/documents", json=payload)
    assert resp.status_code == 202
    doc_id = resp.json()["document"]["id"]

    # Inline mode: the background task has finished once the ASGI call returns.
    detail = (await client.get(f"/api/v1/documents/{doc_id}")).json()
    assert detail["status"] == "ready"
    assert detail["chunks"][0]["heading"] == "Планшеты"

    trace = await _search(client, query="планшет Зефир-9")
    assert trace["hits"][0]["document_id"] == doc_id

    dup = await client.post("/api/v1/documents", json=payload)
    assert dup.status_code == 200
    assert dup.json() == {**dup.json(), "duplicate": True}
    assert dup.json()["document"]["id"] == doc_id

    assert (await client.post(f"/api/v1/documents/{doc_id}/reindex")).status_code == 202
    assert (await client.get(f"/api/v1/documents/{doc_id}")).json()["status"] == "ready"

    assert (await client.delete(f"/api/v1/documents/{doc_id}")).status_code == 204
    assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 404
    trace = await _search(client, query="планшет Зефир-9")
    assert all(h["document_id"] != doc_id for h in trace["hits"])


async def test_unknown_product_sku_is_400(client):
    resp = await client.post(
        "/api/v1/documents",
        json={"title": "x", "content": "уникальный текст 123", "product_sku": "NOPE"},
    )
    assert resp.status_code == 400


async def test_document_stats(client):
    stats = (await client.get("/api/v1/documents/stats")).json()
    assert stats["ready"]["documents"] >= SEED_DOCS
