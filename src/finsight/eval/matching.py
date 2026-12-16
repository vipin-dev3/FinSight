"""Decide whether a chunk contains a benchmark question's gold evidence.

FinanceBench evidence comes from PDF text and page numbers, while our chunks come from the
filing's HTML, so page numbers cannot be compared and the texts differ in layout. Instead
both texts are reduced to word 3-grams ("shingles") and compared by overlap. Numbers are
compared separately because tables extracted from PDFs often come out in a different order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from finsight.textutil import tokenize

_YEAR = re.compile(r"(19|20)\d\d")


def shingles(tokens: list[str], n: int = 3) -> frozenset[tuple[str, ...]]:
    """Set of word n-grams (a single shingle if the text is shorter than ``n`` tokens)."""
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


@dataclass(frozen=True)
class Fingerprint:
    """Word 3-grams plus the "significant" numbers of a text."""

    shingles: frozenset[tuple[str, ...]]
    numbers: frozenset[str]

    @classmethod
    def from_text(cls, text: str) -> Fingerprint:
        """Fingerprint of ``text``. Years such as 2022 are not significant numbers."""
        tokens = tokenize(text)
        numbers = frozenset(
            t
            for t in tokens
            if len(t) >= 3 and any(c.isdigit() for c in t) and not _YEAR.fullmatch(t)
        )
        return cls(shingles(tokens), numbers)


@dataclass(frozen=True)
class Overlap:
    """How much of the evidence a chunk contains."""

    fraction: float  # share of the evidence's 3-grams found in the chunk
    shared: int  # number of shared 3-grams
    numeric_fraction: float  # share of the evidence's significant numbers found in the chunk
    n_numbers: int  # significant numbers in the evidence


def overlap(evidence: Fingerprint, chunk: Fingerprint) -> Overlap:
    """Overlap of ``evidence`` with one chunk."""
    shared = len(evidence.shingles & chunk.shingles)
    fraction = shared / len(evidence.shingles) if evidence.shingles else 0.0
    numeric = (
        len(evidence.numbers & chunk.numbers) / len(evidence.numbers) if evidence.numbers else 0.0
    )
    return Overlap(fraction, shared, numeric, len(evidence.numbers))


def is_hit(
    value: Overlap,
    *,
    min_fraction: float = 0.5,
    min_shared: int = 30,
    min_numbers: int = 4,
    min_numeric_fraction: float = 0.8,
) -> bool:
    """A chunk is a hit if it holds at least one of:

    * half of the evidence text (short evidence that fits inside a chunk),
    * 30 shared 3-grams (long evidence that spans several chunks: this chunk lies inside it),
    * 80 percent of the evidence's numbers, for number-heavy table evidence with 4+ numbers.
    """
    return (
        value.fraction >= min_fraction
        or value.shared >= min_shared
        or (value.n_numbers >= min_numbers and value.numeric_fraction >= min_numeric_fraction)
    )


def coverage(evidence: Fingerprint, chunks: Iterable[Fingerprint]) -> float:
    """Share of the evidence's 3-grams present anywhere in ``chunks`` (the filing's index)."""
    if not evidence.shingles:
        return 0.0
    union: set[tuple[str, ...]] = set()
    for chunk in chunks:
        union |= chunk.shingles & evidence.shingles
    return len(union) / len(evidence.shingles)
