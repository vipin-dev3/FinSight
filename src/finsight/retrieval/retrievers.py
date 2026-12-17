"""Sparse and hybrid retrievers (the dense retriever is :class:`VectorIndex` itself)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from finsight.retrieval.bm25 import BM25
from finsight.retrieval.types import Retriever, SearchHit
from finsight.textutil import tokenize


class Bm25Retriever:
    """Keyword retriever over an in-memory list of chunks."""

    def __init__(
        self,
        chunks: Sequence[SearchHit],
        *,
        query_fn: Callable[[str], str] | None = None,
    ) -> None:
        """Index ``chunks``; ``query_fn`` (for example clean_query) rewrites each query."""
        self._query_fn = query_fn or (lambda q: q)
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

        tokens = tokenize(self._query_fn(query))
        ranked = self._bm25.top(tokens, k, allowed=allowed if wanted else None)
        return [
            SearchHit(
                id=self._chunks[i].id,
                text=self._chunks[i].text,
                score=score,
                metadata=self._chunks[i].metadata,
            )
            for i, score in ranked
        ]


def fuse_rrf(
    rankings: Sequence[Sequence[str]],
    *,
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of weight / (rrf_k + rank(d)).

    Ranks start at 1. Only ranks matter, so BM25 scores and cosine similarities (which live
    on different scales) can be combined without any normalisation.
    """
    weights = weights if weights is not None else [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for weight, ranking in zip(weights, rankings, strict=True):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (rrf_k + rank)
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
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """``weights`` are the (dense, sparse) weights of the fusion."""
        self._weights = weights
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
        fused = fuse_rrf(
            [[h.id for h in hits] for hits in lists], rrf_k=self._rrf_k, weights=self._weights
        )
        return [
            SearchHit(
                id=doc_id,
                text=by_id[doc_id].text,
                score=score,
                metadata=by_id[doc_id].metadata,
            )
            for doc_id, score in fused[:k]
        ]
