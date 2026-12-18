import itertools

import pytest

from app.rag.chunking import (
    ChunkerConfig,
    chunk_markdown,
    estimate_tokens,
    split_sections,
    split_sentences,
)


def test_sections_keep_heading_path_and_ignore_code_blocks():
    md = (
        "# Обзор\nвступление\n\n## Камера\nтекст камеры\n\n### Ночь\nночной режим\n\n"
        "## Экран\n```\n# не заголовок\n```\n"
    )
    sections = split_sections(md)
    assert [s.heading for s in sections] == [
        "Обзор",
        "Обзор > Камера",
        "Обзор > Камера > Ночь",
        "Обзор > Экран",
    ]
    assert "# не заголовок" in sections[-1].body


def test_text_before_first_heading_has_no_heading():
    [section] = split_sections("просто текст")
    assert section.heading is None


def test_split_sentences_ru():
    assert split_sentences("Цена упала. Почему? Выход iPhone 18! Конец") == [
        "Цена упала.",
        "Почему?",
        "Выход iPhone 18!",
        "Конец",
    ]


def _long_paragraph(n: int) -> str:
    return " ".join(f"Предложение номер {i} про цену смартфона." for i in range(n))


def test_chunks_respect_max_tokens_and_overlap():
    cfg = ChunkerConfig(max_tokens=60, overlap_tokens=15, min_tokens=5)
    chunks = chunk_markdown("# Раздел\n" + _long_paragraph(30), cfg)
    assert len(chunks) > 3
    assert all(c.token_estimate <= cfg.max_tokens for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # Each chunk starts with the last sentence of the previous one.
    for prev, nxt in itertools.pairwise(chunks):
        last_sentence = split_sentences(prev.text)[-1]
        assert nxt.text.startswith(last_sentence)


def test_no_overlap_when_disabled():
    cfg = ChunkerConfig(max_tokens=60, overlap_tokens=0, min_tokens=5)
    chunks = chunk_markdown(_long_paragraph(30), cfg)
    joined = " ".join(c.text for c in chunks)
    assert joined.count("номер 7 ") == 1


def test_huge_sentence_is_split_by_words():
    cfg = ChunkerConfig(max_tokens=20, overlap_tokens=0, min_tokens=1)
    chunks = chunk_markdown("слово " * 200, cfg)
    assert len(chunks) > 5
    assert all(c.token_estimate <= 20 for c in chunks)


def test_tiny_tail_is_merged():
    cfg = ChunkerConfig(max_tokens=100, overlap_tokens=0, min_tokens=10)
    text = ("a" * 300) + "\n\n" + ("b" * 300) + "\n\nхвост"
    chunks = chunk_markdown(text, cfg)
    assert chunks[-1].text.endswith("хвост")
    assert all(c.text != "хвост" for c in chunks)


def test_chunks_do_not_cross_sections():
    chunks = chunk_markdown("# A\nпервый\n\n# B\nвторой")
    assert [(c.heading, c.text) for c in chunks] == [("A", "первый"), ("B", "второй")]


def test_invalid_config():
    with pytest.raises(ValueError):
        chunk_markdown("x", ChunkerConfig(max_tokens=10, overlap_tokens=10))


def test_estimate_tokens_minimum_one():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 40) == 10
