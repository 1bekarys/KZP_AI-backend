from app.rag.context import build_context
from app.schemas.rag import RagHit
from app.seed.docs_loader import parse_front_matter


def _hit(chunk_id: int, score: float, text: str) -> RagHit:
    return RagHit(
        rank=chunk_id,
        score=score,
        chunk_id=chunk_id,
        chunk_index=0,
        document_id=1,
        document_title="Док",
        doc_type="review",
        product_id=None,
        heading="Раздел",
        text=text,
    )


def test_context_orders_by_score_and_tags_sources():
    ctx = build_context([_hit(1, 0.5, "второй"), _hit(2, 0.9, "первый")], max_tokens=1000)
    assert [s.chunk_id for s in ctx.sources] == [2, 1]
    assert [s.sid for s in ctx.sources] == ["S1", "S2"]
    assert ctx.text.startswith("[S1] Док — Раздел (тип: review)\nпервый")
    assert "[S2]" in ctx.text


def test_context_skips_duplicates_and_respects_budget():
    hits = [_hit(1, 0.9, "x" * 200), _hit(2, 0.8, "x" * 200), _hit(3, 0.7, "y" * 400)]
    ctx = build_context(hits, max_tokens=80)
    assert [s.chunk_id for s in ctx.sources] == [1]
    assert ctx.dropped_for_budget == 1
    assert ctx.token_estimate <= 80


def test_empty_context():
    ctx = build_context([], max_tokens=100)
    assert ctx.text == "" and ctx.sources == []


def test_front_matter():
    meta, body = parse_front_matter("---\ntitle: Заголовок: с двоеточием\nsku: X\n---\n# Тело")
    assert meta == {"title": "Заголовок: с двоеточием", "sku": "X"}
    assert body == "# Тело"
