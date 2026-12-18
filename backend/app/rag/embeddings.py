"""Embedding providers (stage 2 of the RAG pipeline).

All providers return L2-normalised vectors of EMBEDDING_DIM, so cosine similarity
equals the dot product and scores are comparable across queries.
"""

import asyncio
import hashlib
import logging
import math
import re
from typing import Literal, Protocol

import httpx

from app.core.config import Settings
from app.db.models_rag import EMBEDDING_DIM

log = logging.getLogger(__name__)

InputType = Literal["document", "query"]


class EmbeddingProvider(Protocol):
    model_name: str
    dim: int

    async def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]: ...


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


class HashingEmbedder:
    """Offline embedder: hashed word unigrams + in-word character trigrams.

    Captures lexical overlap only (no semantics), but is deterministic and free:
    used in tests/CI and when no API key is configured. Character trigrams make
    Russian inflections ("цена", "цены", "цене") land close to each other.
    """

    model_name = "hashing-v1"

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            idx, sign = self._bucket(f"w:{word}")
            vec[idx] += sign
            padded = f"^{word}$"
            for i in range(len(padded) - 2):
                idx, sign = self._bucket(f"c:{padded[i : i + 3]}")
                vec[idx] += 0.3 * sign
        return l2_normalize(vec)

    async def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class VoyageEmbedder:
    """Voyage AI REST API (https://docs.voyageai.com/reference/embeddings-api).

    Uses input_type so queries and documents get the asymmetric retrieval prompts,
    and requests EMBEDDING_DIM via output_dimension.
    """

    URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(
        self,
        api_key: str,
        model: str = "voyage-4",
        dim: int = EMBEDDING_DIM,
        batch_size: int = 64,
        client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
    ):
        self.model_name = model
        self.dim = dim
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._client = client or httpx.AsyncClient(
            timeout=30.0, headers={"Authorization": f"Bearer {api_key}"}
        )

    async def _request(self, batch: list[str], input_type: InputType) -> list[list[float]]:
        payload = {
            "input": batch,
            "model": self.model_name,
            "input_type": input_type,
            "output_dimension": self.dim,
        }
        for attempt in range(self.max_retries + 1):
            resp = await self._client.post(self.URL, json=payload)
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if retryable and attempt < self.max_retries:
                delay = 2**attempt
                log.warning("voyage %s, retry in %ss", resp.status_code, delay)
                await asyncio.sleep(delay)
                continue
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            return [l2_normalize(d["embedding"]) for d in data]
        raise RuntimeError("unreachable")

    async def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(await self._request(texts[i : i + self.batch_size], input_type))
        return vectors

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "voyage":
        if settings.voyage_api_key is None or not settings.voyage_api_key.get_secret_value():
            raise RuntimeError("EMBEDDING_PROVIDER=voyage requires VOYAGE_API_KEY")
        return VoyageEmbedder(
            settings.voyage_api_key.get_secret_value(),
            model=settings.voyage_model,
            batch_size=settings.embedding_batch_size,
        )
    return HashingEmbedder()
