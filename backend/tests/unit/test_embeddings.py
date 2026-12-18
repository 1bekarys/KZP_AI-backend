import json
import math

import httpx
import pytest

from app.rag import embeddings
from app.rag.embeddings import HashingEmbedder, VoyageEmbedder


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_hashing_embedder_deterministic_and_normalized():
    emb = HashingEmbedder(dim=256)
    [a, b] = await emb.embed(["Цена на iPhone 18", "Цена на iPhone 18"], "document")
    assert a == b
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)


async def test_hashing_embedder_similarity_ranks_lexical_overlap():
    emb = HashingEmbedder()
    q, close, far = await emb.embed(
        [
            "почему подешевел iPhone 17",
            "iPhone 17 подешевел после выхода iPhone 18",
            "рассрочка и гарантия в магазине",
        ],
        "query",
    )
    assert _cos(q, close) > _cos(q, far)


async def test_hashing_embedder_handles_russian_inflection():
    emb = HashingEmbedder()
    q, inflected, other = await emb.embed(
        ["цены телевизоров", "цена телевизора", "камера"], "query"
    )
    # Different word forms share no whole words, only character trigrams.
    assert _cos(q, inflected) > 0.2
    assert _cos(q, inflected) > _cos(q, other) + 0.15


def _voyage_handler(calls, fail_first: int = 0):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) <= fail_first:
            return httpx.Response(429, json={"detail": "rate limited"})
        # Return data out of order to check sorting by index.
        data = [
            {"object": "embedding", "index": i, "embedding": [float(i + 1), 0.0, 0.0]}
            for i in range(len(body["input"]))
        ]
        return httpx.Response(
            200, json={"data": list(reversed(data)), "usage": {"total_tokens": 1}}
        )

    return handler


async def test_voyage_embedder_payload_batching_and_order():
    calls: list[dict] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(_voyage_handler(calls)))
    emb = VoyageEmbedder("key", model="voyage-4", dim=3, batch_size=2, client=client)
    vectors = await emb.embed(["a", "b", "c"], "query")

    assert [c["input"] for c in calls] == [["a", "b"], ["c"]]
    assert calls[0] == {
        "input": ["a", "b"],
        "model": "voyage-4",
        "input_type": "query",
        "output_dimension": 3,
    }
    assert vectors == [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]  # normalized


async def test_voyage_embedder_retries_on_429(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(embeddings.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(_voyage_handler(calls, fail_first=2)))
    emb = VoyageEmbedder("key", dim=3, client=client)
    assert len(await emb.embed(["a"], "document")) == 1
    assert len(calls) == 3


async def test_voyage_embedder_gives_up(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(embeddings.asyncio, "sleep", no_sleep)
    calls: list[dict] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(_voyage_handler(calls, fail_first=9)))
    emb = VoyageEmbedder("key", dim=3, client=client, max_retries=2)
    with pytest.raises(httpx.HTTPStatusError):
        await emb.embed(["a"], "document")
    assert len(calls) == 3
