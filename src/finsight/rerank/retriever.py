"""A retriever that reorders another retriever's candidates with a cross-encoder."""

from __future__ import annotations

from typing import Literal

from finsight.rerank.scorer import Scorer
from finsight.retrieval.retrievers import fuse_rrf
from finsight.retrieval.types import Retriever, SearchHit


class RerankingRetriever:
    """Fetch ``candidates`` chunks from ``base``, rescore them, return the best ``k``.

    The reranker can only reorder what the base retriever found, so recall@candidates of the base
    retriever is the ceiling for recall@k after reranking.

    With ``blend="rrf"`` the final order fuses the base ranking and the reranker ranking
    (Reciprocal Rank Fusion), which limits the damage when the reranker is unreliable on some kinds
    of passages (for example number-heavy tables) while keeping its help on others.
    """

    def __init__(
        self,
        base: Retriever,
        scorer: Scorer,
        *,
        candidates: int = 50,
        blend: Literal["none", "rrf"] = "none",
    ) -> None:
        self._base = base
        self._scorer = scorer
        self._candidates = candidates
        self._blend = blend

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        """Top ``k`` of the base retriever's candidates, ordered by the (blended) score."""
        pool = self._base.search(
            query,
            max(self._candidates, k),
            ticker=ticker,
            fiscal_year=fiscal_year,
            section=section,
        )
        scores = self._scorer.score(query, [hit.text for hit in pool])
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
        if self._blend == "rrf":
            position = {hit.id: i for i, hit in enumerate(pool)}
            fused = fuse_rrf([[h.id for h in pool], [pool[i].id for i in order]])
            ranked = [(position[doc_id], value) for doc_id, value in fused]
        else:
            ranked = [(i, scores[i]) for i in order]
        return [
            SearchHit(id=pool[i].id, text=pool[i].text, score=value, metadata=pool[i].metadata)
            for i, value in ranked[:k]
        ]
