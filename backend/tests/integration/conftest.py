"""Integration tests run against a real PostgreSQL+pgvector (TEST_DATABASE_URL).

The schema is built by the real Alembic migrations (downgrade to base, then upgrade head),
so migrations are tested on every run. Data is the deterministic synthetic seed.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient

from app.cache.redis_cache import Cache
from app.db.session import dispose_engine, get_sessionmaker, init_engine
from app.main import app
from app.rag.embeddings import HashingEmbedder
from app.seed.__main__ import load
from app.seed.docs_loader import load_documents

TEST_DB_URL = os.getenv("TEST_DATABASE_URL")
SEED_END = date(2026, 12, 1)
SEED_DAYS = 120

pytestmark = pytest.mark.integration


def pytest_collection_modifyitems(items):
    if TEST_DB_URL:
        return
    skip = pytest.mark.skip(reason="TEST_DATABASE_URL not set")
    for item in items:
        if "integration" in str(item.fspath):
            item.add_marker(skip)


def _alembic_config() -> Config:
    root = Path(__file__).resolve().parents[2]
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.attributes["database_url"] = TEST_DB_URL
    return cfg


@pytest.fixture(scope="session")
async def seeded_db() -> AsyncIterator[None]:
    cfg = _alembic_config()
    # env.py calls asyncio.run(), so run Alembic outside this event loop.
    await asyncio.to_thread(command.downgrade, cfg, "base")
    await asyncio.to_thread(command.upgrade, cfg, "head")

    init_engine(TEST_DB_URL)
    async with get_sessionmaker()() as session:
        await load(session, days=SEED_DAYS, seed=7, end_date=SEED_END)
        await load_documents(session, HashingEmbedder())
    yield
    await dispose_engine()


@pytest.fixture(scope="session")
async def client(seeded_db) -> AsyncIterator[AsyncClient]:
    # ASGITransport skips lifespan: wire state by hand (engine is set up by seeded_db).
    app.state.cache = Cache(None)
    app.state.embedder = HashingEmbedder()
    app.state.arq_pool = None
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
