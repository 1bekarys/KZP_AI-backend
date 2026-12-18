"""Grounding check: every number in the answer must exist in the evidence or the question.

This is deliberately simple and deterministic: it catches hallucinated prices and
percentages, it does not try to verify wording or reasoning.
"""

import re
from collections.abc import Iterable
from typing import Any

from app.schemas.ask import GroundingReport

# 650 000 / 650 000,50 / 20,5 / 20.49 / 1200 — thin/regular spaces as thousands separators.
_NUMBER = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)")
_CITATION = re.compile(r"\[([QD]\d+)\]")

# Small integers are too ambiguous to check ("3 месяца", "топ-5", "iPhone 18", "2 магазина").
MIN_CHECKED = 32


def parse_numbers(text: str) -> list[tuple[str, float]]:
    found = []
    for match in _NUMBER.finditer(text):
        raw = match.group(0)
        normalized = re.sub(r"[ \u00a0\u202f]", "", raw).replace(",", ".")
        try:
            found.append((raw, float(normalized)))
        except ValueError:
            continue
    return found


def _walk_numbers(value: Any) -> Iterable[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, str):
        for _, num in parse_numbers(value):
            yield num
    elif isinstance(value, dict):
        for v in value.values():
            yield from _walk_numbers(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _walk_numbers(v)


def _matches(value: float, known: Iterable[float]) -> bool:
    for k in known:
        if abs(value - k) <= 1e-6:
            return True
        # Rounding allowed: 20.49 -> "20,5" or "20"; 572 330 -> "572 330".
        if abs(k) >= 1 and abs(value - k) <= max(0.51, abs(k) * 0.0005):
            return True
        # Negative changes are often written without the sign ("упала на 12,3%").
        if abs(value + k) <= max(0.51, abs(k) * 0.0005):
            return True
    return False


def check_grounding(
    answer: str, evidence_data: list[Any], question: str, known_ids: set[str]
) -> GroundingReport:
    known = list(_walk_numbers(evidence_data)) + [n for _, n in parse_numbers(question)]
    unsupported: list[str] = []
    checked = 0
    for raw, value in parse_numbers(answer):
        if abs(value) < MIN_CHECKED and float(value).is_integer():
            continue
        checked += 1
        if not _matches(value, known):
            unsupported.append(raw)

    cited = set(_CITATION.findall(answer))
    unknown = sorted(cited - known_ids)
    return GroundingReport(
        passed=not unsupported and not unknown,
        numbers_checked=checked,
        unsupported_numbers=sorted(set(unsupported)),
        unknown_citations=unknown,
        uncited=not cited,
    )
