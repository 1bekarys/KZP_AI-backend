"""Context builder (stage 4): turn ranked chunks into a cited, budgeted LLM context."""

from app.rag.chunking import estimate_tokens
from app.schemas.rag import ContextBundle, ContextSource, RagHit


def build_context(hits: list[RagHit], max_tokens: int) -> ContextBundle:
    """Highest-scoring chunks first, each tagged [S#] so the answer can cite it.

    Exact duplicate texts are skipped; chunks that would exceed the token budget are
    dropped (counted in `dropped_for_budget`) rather than truncated mid-sentence.
    """
    blocks: list[str] = []
    sources: list[ContextSource] = []
    seen: set[str] = set()
    used = 0
    dropped = 0

    for hit in sorted(hits, key=lambda h: h.score, reverse=True):
        key = hit.text.strip()
        if key in seen:
            continue
        sid = f"S{len(sources) + 1}"
        title = f"{hit.document_title} — {hit.heading}" if hit.heading else hit.document_title
        block = f"[{sid}] {title} (тип: {hit.doc_type})\n{hit.text}"
        cost = estimate_tokens(block)
        if used + cost > max_tokens:
            dropped += 1
            continue
        seen.add(key)
        blocks.append(block)
        used += cost
        sources.append(
            ContextSource(
                sid=sid,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                heading=hit.heading,
                score=hit.score,
            )
        )

    return ContextBundle(
        text="\n\n---\n\n".join(blocks),
        sources=sources,
        token_estimate=used,
        dropped_for_budget=dropped,
    )
