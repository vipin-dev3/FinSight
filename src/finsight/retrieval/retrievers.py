"""Sparse and hybrid retrievers (the dense retriever is :class:`VectorIndex` itself)."""

from __future__ import annotations

from collections.abc import Sequence

from finsight.retrieval.bm25 import BM25
from finsight.retrieval.types import Retriever, SearchHit
from finsight.textutil import tokenize


class Bm25Retriever:
    """Keyword retriever over an in-memory list of chunks."""

    def __init__(self, chunks: Sequence[SearchHit]) -> None:
        self._chunks = list(chunks)
        self._bm25 = BM25([tokenize(c.text) for c in self._chunks])

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        """Top ``k`` chunks by BM25 score, optionally filtered by metadata."""
        wanted = {"ticker": ticker, "fiscal_year": fiscal_year, "section": section}
        wanted = {key: value for key, value in wanted.items() if value is not None}

        def allowed(index: int) -> bool:
            meta = self._chunks[index].metadata
            return all(meta.get(key) == value for key, value in wanted.items())

        ranked = self._bm25.top(tokenize(query), k, allowed=allowed if wanted else None)
        return [
            SearchHit(
                id=self._chunks[i].id,
                text=self._chunks[i].text,
                score=score,
                metadata=self._chunks[i].metadata,
            )
            for i, score in ranked
        ]


def fuse_rrf(rankings: Sequence[Sequence[str]], *, rrf_k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (rrf_k + rank(d)).

    Ranks start at 1. Only ranks matter, so BM25 scores and cosine similarities (which live
    on different scales) can be combined without any normalisation.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """Dense plus sparse retrieval fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        *,
        candidate_k: int = 50,
        rrf_k: int = 60,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        """Fuse the top ``candidate_k`` of both retrievers and return the best ``k``."""
        filters = {"ticker": ticker, "fiscal_year": fiscal_year, "section": section}
        lists = [
            r.search(query, self._candidate_k, **filters)  # type: ignore[arg-type]
            for r in (self._dense, self._sparse)
        ]
        by_id = {hit.id: hit for hits in reversed(lists) for hit in hits}
        fused = fuse_rrf([[h.id for h in hits] for hits in lists], rrf_k=self._rrf_k)
        return [
            SearchHit(
                id=doc_id,
                text=by_id[doc_id].text,
                score=score,
                metadata=by_id[doc_id].metadata,
            )
            for doc_id, score in fused[:k]
        ]
