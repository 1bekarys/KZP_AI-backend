"""Tools the LLM can call. Each wraps an existing use case; the LLM never writes SQL.

Every result gets an evidence id: Q# for SQL-backed numbers, D# for document chunks.
The final answer must cite these ids, and the grounding check verifies that every
number in the answer appears in some tool result.
"""

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Literal

import anthropic
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.analytics.service import AnalyticsService
from app.cache.redis_cache import Cache
from app.core.config import get_settings
from app.core.errors import DomainError
from app.rag.embeddings import EmbeddingProvider
from app.rag.retriever import Retriever, SearchFilters
from app.repositories.products import ProductRepository

Category = Literal["smartphone", "laptop", "tv", "headphones"]


# ---------- argument schemas (sent to the model as strict JSON schemas) ----------


class SearchProductsArgs(BaseModel):
    query: str = Field(description="Product name or part of it, e.g. 'iphone 18', 'galaxy s26'")
    category: Category | None = Field(None, description="Optional category filter")
    limit: int = Field(5, ge=1, le=20)


class PriceHistoryArgs(BaseModel):
    product_id: int = Field(description="Product id from search_products")
    days: int = Field(90, ge=2, le=365, description="Window length ending at the latest data day")


class PriceDropsArgs(BaseModel):
    min_drop_pct: float = Field(description="Minimum price drop in percent, e.g. 10")
    days: int = Field(30, ge=2, le=365)
    category: Category | None = None
    limit: int = Field(10, ge=1, le=30)


class BestValueArgs(BaseModel):
    category: Category
    limit: int = Field(5, ge=1, le=20)


class SearchDocumentsArgs(BaseModel):
    query: str = Field(description="What to look for, in the user's language")
    product_id: int | None = Field(None, description="Restrict to documents about this product")
    doc_type: Literal["review", "spec", "market_note", "store_policy"] | None = None
    top_k: int = Field(4, ge=1, le=8)


# ---------- execution context: shared session + evidence registry ----------


@dataclass
class Evidence:
    id: str
    kind: Literal["sql", "document"]
    tool: str
    args: dict
    summary: str
    data: Any


@dataclass
class ToolContext:
    session: AsyncSession
    cache: Cache
    embedder: EmbeddingProvider
    evidence: dict[str, Evidence] = field(default_factory=dict)
    _q: int = 0
    _d: int = 0

    def add_sql(self, tool: str, args: dict, summary: str, data: Any) -> str:
        self._q += 1
        eid = f"Q{self._q}"
        self.evidence[eid] = Evidence(eid, "sql", tool, args, summary, data)
        return eid

    def add_doc(self, args: dict, summary: str, data: Any) -> str:
        self._d += 1
        eid = f"D{self._d}"
        self.evidence[eid] = Evidence(eid, "document", "search_documents", args, summary, data)
        return eid


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        # Python mode keeps Decimal (json mode would turn prices into strings).
        return _jsonable(value.model_dump())
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return float(value) if value != value.to_integral() else int(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


# ---------- handlers ----------


async def search_products(ctx: ToolContext, a: SearchProductsArgs) -> dict:
    items, total = await ProductRepository(ctx.session).search(
        query=a.query, category=a.category, limit=a.limit
    )
    products = [
        {
            "product_id": p.id,
            "name": p.name,
            "brand": p.brand,
            "category": p.category,
            "performance_score": p.performance_score,
            "specs": p.specs,
        }
        for p in items
    ]
    if not products:
        # Fall back to any single matching word, so "айфон 18" style partial queries still work.
        for word in a.query.split():
            more, _ = await ProductRepository(ctx.session).search(
                query=word, category=a.category, limit=a.limit
            )
            products += [
                {"product_id": p.id, "name": p.name, "category": p.category}
                for p in more
                if all(p.id != x["product_id"] for x in products)
            ]
    eid = ctx.add_sql("search_products", a.model_dump(), f"{len(products)} products", products)
    return {"evidence_id": eid, "total": max(total, len(products)), "products": products}


def _weekly(daily: list[dict]) -> list[dict]:
    """Downsample a daily series to one point per 7 days (keeps the tool result small)."""
    points = daily[::-1][::7][::-1]
    return [{"day": p["day"], "min_price": p["min_price"]} for p in points]


async def get_price_history(ctx: ToolContext, a: PriceHistoryArgs) -> dict:
    history = await AnalyticsService(ctx.session, ctx.cache).price_history(a.product_id, a.days)
    data = _jsonable(history)
    latest_by_store = [
        {"store": s["store"], **s["points"][-1]} for s in data["by_store"] if s["points"]
    ]
    result = {
        "product": {"product_id": data["product"]["id"], "name": data["product"]["name"]},
        "currency": "KZT",
        "stats": data["stats"],
        "weekly_min_price": _weekly(data["daily"]),
        "latest_price_by_store": latest_by_store,
    }
    summary = f"{data['product']['name']}: {a.days} дн., изменение {data['stats']['change_pct']}%"
    eid = ctx.add_sql("get_price_history", a.model_dump(), summary, data)
    return {"evidence_id": eid, **result}


async def find_price_drops(ctx: ToolContext, a: PriceDropsArgs) -> dict:
    res = await AnalyticsService(ctx.session, ctx.cache).price_drops(
        min_drop_pct=a.min_drop_pct, days=a.days, category=a.category, limit=a.limit
    )
    data = _jsonable(res)
    items = [
        {
            "product_id": i["product"]["id"],
            "name": i["product"]["name"],
            "category": i["product"]["category"],
            "baseline_day": i["baseline_day"],
            "baseline_price": i["baseline_price"],
            "current_day": i["current_day"],
            "current_price": i["current_price"],
            "drop_abs": i["drop_abs"],
            "drop_pct": i["drop_pct"],
        }
        for i in data["items"]
    ]
    summary = f"{len(items)} товаров подешевели на ≥{a.min_drop_pct}% за {a.days} дн."
    eid = ctx.add_sql("find_price_drops", a.model_dump(), summary, data)
    return {"evidence_id": eid, "as_of": data["as_of"], "currency": "KZT", "items": items}


async def rank_best_value(ctx: ToolContext, a: BestValueArgs) -> dict:
    res = await AnalyticsService(ctx.session, ctx.cache).best_value(
        category=a.category, limit=a.limit
    )
    data = _jsonable(res)
    items = [
        {
            "rank": i["rank"],
            "product_id": i["product"]["id"],
            "name": i["product"]["name"],
            "current_price": i["current_price"],
            "performance_score": i["performance_score"],
            "price_per_point": i["price_per_point"],
        }
        for i in data["items"]
    ]
    summary = f"Рейтинг цена/производительность: {a.category}, топ-{len(items)}"
    eid = ctx.add_sql("rank_best_value", a.model_dump(), summary, data)
    return {
        "evidence_id": eid,
        "as_of": data["as_of"],
        "currency": "KZT",
        "metric": "price_per_point = current_price / performance_score (lower is better)",
        "items": items,
    }


async def search_documents(ctx: ToolContext, a: SearchDocumentsArgs) -> dict:
    s = get_settings()
    trace = await Retriever(ctx.session, ctx.embedder, ctx.cache).search(
        a.query,
        top_k=a.top_k,
        min_score=s.rag_min_score,
        filters=SearchFilters(product_id=a.product_id, doc_type=a.doc_type),
        context_max_tokens=s.rag_context_max_tokens,
    )
    chunks = []
    for hit in trace.hits:
        title = f"{hit.document_title} — {hit.heading}" if hit.heading else hit.document_title
        eid = ctx.add_doc(
            a.model_dump(),
            title,
            {
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "score": hit.score,
                "title": title,
                "text": hit.text,
            },
        )
        chunks.append({"evidence_id": eid, "title": title, "score": hit.score, "text": hit.text})
    note = None if chunks else "No relevant documents found."
    return {"chunks": chunks, "note": note}


# ---------- registry ----------


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], Awaitable[dict]]

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": anthropic.transform_schema(self.args_model),
            "strict": True,
        }


TOOLS: list[ToolSpec] = [
    ToolSpec(
        "search_products",
        "Find products in the catalog by name. Use it first to resolve a product mentioned "
        "by the user into a product_id. Returns id, name, category, performance_score, specs.",
        SearchProductsArgs,
        search_products,
    ),
    ToolSpec(
        "get_price_history",
        "Price history of one product computed by SQL: start/end/min/max price, absolute and "
        "percent change over the window, weekly cheapest price, latest price per store. "
        "Use for 'how did the price change', 'what is the price now', 'cheapest store'.",
        PriceHistoryArgs,
        get_price_history,
    ),
    ToolSpec(
        "find_price_drops",
        "Products whose cheapest price dropped by at least min_drop_pct percent within the "
        "last `days` days, computed by SQL. Use for 'what got cheaper', 'discounts'.",
        PriceDropsArgs,
        find_price_drops,
    ),
    ToolSpec(
        "rank_best_value",
        "Rank products in a category by price per performance point (current cheapest price / "
        "performance score, lower is better), computed by SQL. Use for 'best value', "
        "'most profitable price/performance'.",
        BestValueArgs,
        rank_best_value,
    ),
    ToolSpec(
        "search_documents",
        "Semantic search over reviews, spec guides, market notes and store policies. Use it to "
        "EXPLAIN prices (why something is more expensive, why a price dropped, what you pay "
        "for). Never use document text as a source of current prices or statistics.",
        SearchDocumentsArgs,
        search_documents,
    ),
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def tool_definitions() -> list[dict]:
    return [t.definition() for t in TOOLS]


@dataclass
class ToolRun:
    name: str
    input: dict
    output: dict | None
    is_error: bool
    duration_ms: float


async def run_tool(ctx: ToolContext, name: str, raw_input: dict) -> tuple[str, ToolRun]:
    """Execute one tool call; errors are returned to the model, not raised."""
    started = time.perf_counter()
    spec = TOOLS_BY_NAME.get(name)
    output: dict
    is_error = False
    try:
        if spec is None:
            raise DomainError(f"Unknown tool {name!r}")
        args = spec.args_model.model_validate(raw_input)
        output = _jsonable(await spec.handler(ctx, args))
    except (ValidationError, DomainError) as exc:
        is_error = True
        message = exc.message if isinstance(exc, DomainError) else str(exc)
        output = {"error": message}
    run = ToolRun(name, raw_input, output, is_error, (time.perf_counter() - started) * 1000)
    return json.dumps(output, ensure_ascii=False), run
