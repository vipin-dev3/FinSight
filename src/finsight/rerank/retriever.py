"""A retriever that reorders another retriever's candidates with a cross-encoder."""

from __future__ import annotations

from finsight.rerank.scorer import Scorer
from finsight.retrieval.types import Retriever, SearchHit


class RerankingRetriever:
    """Fetch ``candidates`` chunks from ``base``, rescore them, return the best ``k``.

    The reranker can only reorder what the base retriever found, so recall@candidates of the base
    retriever is the ceiling for recall@k after reranking.
    """

    def __init__(self, base: Retriever, scorer: Scorer, *, candidates: int = 50) -> None:
        self._base = base
        self._scorer = scorer
        self._candidates = candidates

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        """Top ``k`` of the base retriever's candidates, ordered by cross-encoder score."""
        pool = self._base.search(
            query,
            max(self._candidates, k),
            ticker=ticker,
            fiscal_year=fiscal_year,
            section=section,
        )
        scores = self._scorer.score(query, [hit.text for hit in pool])
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
        return [
            SearchHit(id=pool[i].id, text=pool[i].text, score=scores[i], metadata=pool[i].metadata)
            for i in order[:k]
        ]
