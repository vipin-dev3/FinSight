"""Tests for the reranking retriever (with a fake scorer, no model needed)."""

from __future__ import annotations

from collections.abc import Sequence

from finsight.rerank.retriever import RerankingRetriever
from finsight.retrieval.types import SearchHit


def hit(doc_id: str, text: str) -> SearchHit:
    return SearchHit(id=doc_id, text=text, score=0.0, metadata={"section": "7"})


class FixedRetriever:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.calls: list[dict[str, object]] = []

    def search(self, query: str, k: int = 5, **filters: object) -> list[SearchHit]:
        self.calls.append({"k": k, **filters})
        return self.hits[:k]


class KeywordScorer:
    """Scores a passage by how many query words it contains."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = set(query.split())
        return [float(len(words & set(p.split()))) for p in passages]


HITS = [hit("a", "nothing relevant"), hit("b", "revenue growth asia"), hit("c", "revenue only")]


def test_reorders_candidates_by_scorer() -> None:
    result = RerankingRetriever(FixedRetriever(HITS), KeywordScorer()).search("revenue growth", k=3)
    assert [h.id for h in result] == ["b", "c", "a"]
    assert result[0].score == 2.0
    assert result[0].metadata == {"section": "7"}


def test_returns_only_k_and_keeps_order_for_ties() -> None:
    result = RerankingRetriever(FixedRetriever(HITS), KeywordScorer()).search("zzz", k=2)
    assert [h.id for h in result] == ["a", "b"]  # all scores 0: original order kept


def test_fetches_candidates_not_k_from_the_base_and_passes_filters() -> None:
    base = FixedRetriever(HITS)
    RerankingRetriever(base, KeywordScorer(), candidates=50).search(
        "q", k=5, ticker="ACME", fiscal_year=2022
    )
    assert base.calls[0]["k"] == 50
    assert base.calls[0]["ticker"] == "ACME" and base.calls[0]["fiscal_year"] == 2022


def test_empty_candidate_list() -> None:
    assert RerankingRetriever(FixedRetriever([]), KeywordScorer()).search("q", k=3) == []


class ReverseScorer:
    """Prefers the candidates the base retriever ranked last."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(i) for i in range(len(passages))]


def test_rrf_blend_mixes_base_and_reranker_orders() -> None:
    base = FixedRetriever([hit("a", "x"), hit("b", "y"), hit("c", "z")])
    pure = RerankingRetriever(base, ReverseScorer()).search("q", k=3)
    blended = RerankingRetriever(base, ReverseScorer(), blend="rrf").search("q", k=3)
    assert [h.id for h in pure] == ["c", "b", "a"]
    assert [h.id for h in blended] == ["a", "c", "b"]  # a and c tie, b (middle in both) trails
    assert {h.id for h in blended} == {"a", "b", "c"}


def test_rrf_blend_respects_k() -> None:
    base = FixedRetriever([hit("a", "x"), hit("b", "y"), hit("c", "z")])
    assert len(RerankingRetriever(base, ReverseScorer(), blend="rrf").search("q", k=2)) == 2
