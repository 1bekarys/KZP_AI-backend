"""Load the synthetic markdown documents from app/seed/docs and index them inline."""

import asyncio
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.chunking import ChunkerConfig
from app.rag.documents import create_document
from app.rag.embeddings import EmbeddingProvider
from app.rag.indexer import index_document
from app.schemas.rag import DocumentIn

DOCS_DIR = Path(__file__).parent / "docs"


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Minimal `---\\nkey: value\\n---` front matter parser (flat string values only)."""
    if not text.startswith("---"):
        return {}, text
    _, header, body = text.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.lstrip()


def _read_docs(docs_dir: Path) -> list[tuple[Path, str]]:
    return [(p, p.read_text(encoding="utf-8")) for p in sorted(docs_dir.glob("*.md"))]


async def load_documents(
    session: AsyncSession,
    embedder: EmbeddingProvider,
    cfg: ChunkerConfig | None = None,
    docs_dir: Path = DOCS_DIR,
) -> list[int]:
    files = await asyncio.to_thread(_read_docs, docs_dir)
    ids = []
    for path, text in files:
        meta, body = parse_front_matter(text)
        doc, _ = await create_document(
            session,
            DocumentIn(
                title=meta.get("title", path.stem),
                content=body,
                doc_type=meta.get("doc_type", "other"),
                product_sku=meta.get("sku") or None,
                source=f"seed/{path.name}",
            ),
        )
        result = await index_document(session, doc.id, embedder, cfg)
        if result.status != "ready":
            raise RuntimeError(f"indexing {path.name} failed: {result.error}")
        ids.append(doc.id)
    return ids
