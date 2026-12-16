"""A small BM25 implementation (Okapi BM25 with the Lucene idf), written from scratch."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence


class BM25:
    """Inverted-index BM25 over pre-tokenised documents.

    score(d, q) = sum over query terms t of
        idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    with idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)).
    """

    def __init__(self, docs: Sequence[Sequence[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._n = len(docs)
        self._lengths = [len(d) for d in docs]
        self._avgdl = (sum(self._lengths) / self._n) if self._n else 0.0
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, tokens in enumerate(docs):
            for term, tf in Counter(tokens).items():
                self._postings[term].append((index, tf))
        self._idf = {
            term: math.log(1.0 + (self._n - len(posts) + 0.5) / (len(posts) + 0.5))
            for term, posts in self._postings.items()
        }

    def top(
        self,
        query: Sequence[str],
        k: int,
        *,
        allowed: Callable[[int], bool] | None = None,
    ) -> list[tuple[int, float]]:
        """Return ``(doc_index, score)`` for the best ``k`` documents, best first.

        Args:
            query: Query tokens (repeated tokens count once).
            k: Number of results.
            allowed: Optional predicate on the document index (metadata filtering).
        """
        scores: dict[int, float] = defaultdict(float)
        for term in set(query):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for index, tf in self._postings[term]:
                if allowed is not None and not allowed(index):
                    continue
                norm = self._k1 * (1.0 - self._b + self._b * self._lengths[index] / self._avgdl)
                scores[index] += idf * tf * (self._k1 + 1.0) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]
