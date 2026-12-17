"""Tests for BM25, rank fusion and the hybrid retriever."""

from __future__ import annotations

import pytest

from finsight.retrieval.bm25 import BM25
from finsight.retrieval.retrievers import Bm25Retriever, HybridRetriever, fuse_rrf
from finsight.retrieval.types import SearchHit
from finsight.textutil import tokenize


def hit(doc_id: str, text: str, ticker: str = "ACME", year: int = 2024) -> SearchHit:
    return SearchHit(
        id=doc_id, text=text, score=0.0, metadata={"ticker": ticker, "fiscal_year": year}
    )


CHUNKS = [
    hit("risk", "supply chain disruption and supplier shortages could harm delivery"),
    hit("rev", "net revenue increased 8 percent driven by growth in the asia segment"),
    hit("rev-old", "net revenue decreased in the asia segment", year=2023),
    hit("other", "supply chain suppliers shortages at another company", ticker="OTHR"),
]


def test_bm25_ranks_the_document_with_the_rare_matching_term_first() -> None:
    docs = [tokenize(c.text) for c in CHUNKS]
    ranked = BM25(docs).top(tokenize("asia segment revenue"), 3)
    assert [i for i, _ in ranked][:2] == [1, 2] or [i for i, _ in ranked][:2] == [2, 1]
    assert ranked[0][1] >= ranked[1][1]


def test_bm25_scores_shorter_documents_higher_for_equal_term_counts() -> None:
    bm25 = BM25([["cat", "dog"], ["cat", "dog", "x", "y", "z", "w", "v", "u"]])
    ranked = bm25.top(["cat"], 2)
    assert [i for i, _ in ranked] == [0, 1]


def test_bm25_unknown_terms_and_empty_query() -> None:
    bm25 = BM25([["a", "b"]])
    assert bm25.top(["zzz"], 5) == []
    assert bm25.top([], 5) == []


def test_bm25_retriever_filters_by_metadata() -> None:
    retriever = Bm25Retriever(CHUNKS)
    hits = retriever.search("supply chain shortages", k=5, ticker="OTHR")
    assert [h.id for h in hits] == ["other"]
    hits = retriever.search("net revenue asia", k=5, ticker="ACME", fiscal_year=2023)
    assert [h.id for h in hits] == ["rev-old"]


def test_bm25_numbers_match_across_formatting() -> None:
    retriever = Bm25Retriever(
        [hit("t", "Total net sales | $376,214 | $365,817"), hit("u", "other")]
    )
    assert retriever.search("net sales 376214", k=1)[0].id == "t"


def test_rrf_rewards_agreement_between_rankings() -> None:
    fused = fuse_rrf([["a", "b", "c"], ["c", "a", "d"]], rrf_k=60)
    order = [doc for doc, _ in fused]
    assert order[0] == "a"  # ranks 1 and 2
    assert order.index("c") < order.index("b")  # ranks 3 and 1 beat a single rank 2
    assert set(order) == {"a", "b", "c", "d"}


def test_rrf_value() -> None:
    fused = dict(fuse_rrf([["a"], ["a"]], rrf_k=60))
    assert fused["a"] == pytest.approx(2 / 61)


class FixedRetriever:
    """Returns a fixed ranking regardless of the query."""

    def __init__(self, ids: list[str]) -> None:
        self._hits = [hit(i, f"text of {i}") for i in ids]

    def search(self, query: str, k: int = 5, **filters: object) -> list[SearchHit]:
        return self._hits[:k]


def test_hybrid_fuses_dense_and_sparse() -> None:
    # y is ranked 2nd by dense and 1st by sparse; z is 3rd and 2nd; x and w appear only once.
    hybrid = HybridRetriever(FixedRetriever(["x", "y", "z"]), FixedRetriever(["y", "z", "w"]))
    ids = [h.id for h in hybrid.search("q", k=4)]
    assert ids[:2] == ["y", "z"]
    assert set(ids) == {"x", "y", "z", "w"}


def test_hybrid_respects_k() -> None:
    hybrid = HybridRetriever(FixedRetriever(["a", "b"]), FixedRetriever(["b", "c"]))
    assert len(hybrid.search("q", k=2)) == 2


def test_weighted_rrf_prefers_the_heavier_ranking() -> None:
    first = ["a", "b"]
    second = ["b", "a"]
    assert fuse_rrf([first, second], weights=[3.0, 1.0])[0][0] == "a"
    assert fuse_rrf([first, second], weights=[1.0, 3.0])[0][0] == "b"
    assert fuse_rrf([first, second])[0][0] == "a"  # equal weights: tie broken by id


def test_hybrid_weights_change_the_winner() -> None:
    dense = FixedRetriever(["x", "y"])
    sparse = FixedRetriever(["y", "x"])
    assert HybridRetriever(dense, sparse, weights=(3.0, 1.0)).search("q", k=1)[0].id == "x"
    assert HybridRetriever(dense, sparse, weights=(1.0, 3.0)).search("q", k=1)[0].id == "y"


def test_bm25_retriever_applies_the_query_function() -> None:
    chunks = [
        hit("good", "revenue growth asia segment"),
        hit("noise", "answer the question please"),
    ]
    plain = Bm25Retriever(chunks).search("please answer the question about revenue", k=1)
    cleaned = Bm25Retriever(chunks, query_fn=lambda q: "revenue").search(
        "please answer the question about revenue", k=1
    )
    assert plain[0].id == "noise"
    assert cleaned[0].id == "good"
