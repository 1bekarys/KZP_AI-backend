"""Markdown-aware chunker (stage 1 of the RAG pipeline).

Strategy:
1. Split the document into sections by markdown headings; a chunk never crosses a
   section boundary, and keeps its heading path ("Обзор > Камера") as context.
2. Inside a section, split into paragraphs; paragraphs that are too long are split into
   sentences, and over-long sentences into word windows.
3. Pack these units greedily up to `max_tokens`. Each new chunk starts with the last
   sentences of the previous one (`overlap_tokens`) so a fact on a boundary is not lost.
4. A tiny tail chunk is merged into its predecessor.

Token counts are estimated (~4 chars per token): exact enough for sizing chunks,
no tokenizer dependency.
"""

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[\"«(\[]?[A-ZА-ЯЁ0-9])")


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


@dataclass(frozen=True)
class ChunkerConfig:
    max_tokens: int = 300
    overlap_tokens: int = 50
    min_tokens: int = 40


@dataclass(frozen=True)
class TextChunk:
    index: int
    heading: str | None
    text: str
    token_estimate: int


@dataclass(frozen=True)
class Section:
    heading: str | None
    body: str


def split_sections(markdown: str) -> list[Section]:
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            heading = " > ".join(title for _, title in path) or None
            sections.append(Section(heading, body))
        buffer.clear()

    in_code = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2).strip()
            path = [(lvl, t) for lvl, t in path if lvl < level]
            path.append((level, title))
        else:
            buffer.append(line)
    flush()
    return sections


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _split_words(text: str, max_tokens: int) -> list[str]:
    pieces, current = [], []
    for word in text.split():
        candidate = " ".join([*current, word])
        if current and estimate_tokens(candidate) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _units(body: str, max_tokens: int) -> list[str]:
    """Paragraphs, falling back to sentences / word windows when too long."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if estimate_tokens(paragraph) <= max_tokens:
            units.append(paragraph)
            continue
        for sentence in split_sentences(paragraph):
            if estimate_tokens(sentence) <= max_tokens:
                units.append(sentence)
            else:
                units.extend(_split_words(sentence, max_tokens))
    return units


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    """Last whole sentences of `text` that fit into the overlap budget."""
    if overlap_tokens <= 0:
        return ""
    tail: list[str] = []
    for sentence in reversed(split_sentences(text)):
        if estimate_tokens(" ".join([sentence, *tail])) > overlap_tokens:
            break
        tail.insert(0, sentence)
    return " ".join(tail)


def _pack(units: list[str], cfg: ChunkerConfig) -> list[str]:
    chunks: list[str] = []
    current = ""
    has_new_content = False  # don't emit a chunk that is only overlap
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if current and has_new_content and estimate_tokens(candidate) > cfg.max_tokens:
            chunks.append(current)
            overlap = _overlap_tail(current, cfg.overlap_tokens)
            # Overlap must leave room for the new unit.
            if overlap and estimate_tokens(f"{overlap}\n\n{unit}") > cfg.max_tokens:
                overlap = ""
            current = f"{overlap}\n\n{unit}" if overlap else unit
        else:
            current = candidate
        has_new_content = True
    if current and has_new_content:
        chunks.append(current)

    # Merge a tiny tail into the previous chunk when it still fits reasonably.
    if len(chunks) >= 2 and estimate_tokens(chunks[-1]) < cfg.min_tokens:
        merged = f"{chunks[-2]}\n\n{chunks[-1]}"
        if estimate_tokens(merged) <= int(cfg.max_tokens * 1.2):
            chunks[-2:] = [merged]
    return chunks


def chunk_markdown(markdown: str, cfg: ChunkerConfig | None = None) -> list[TextChunk]:
    cfg = cfg or ChunkerConfig()
    if cfg.overlap_tokens >= cfg.max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    result: list[TextChunk] = []
    for section in split_sections(markdown):
        for text in _pack(_units(section.body, cfg.max_tokens), cfg):
            result.append(TextChunk(len(result), section.heading, text, estimate_tokens(text)))
    return result
