"""Tests for query cleaning."""

from __future__ import annotations

from finsight.retrieval.query import clean_query


def test_removes_stopwords_and_instructions_but_keeps_content_and_numbers() -> None:
    question = (
        "Assume that you are a public equities analyst. Answer the following question by "
        "primarily using information that is shown in the balance sheet: what is the year end "
        "FY2018 net PPNE for 3M? Answer in USD billions."
    )
    cleaned = clean_query(question).split()
    for word in (
        "public",
        "equities",
        "balance",
        "sheet",
        "year",
        "end",
        "fy2018",
        "net",
        "ppne",
        "3m",
        "usd",
        "billions",
    ):
        assert word in cleaned
    for word in ("the", "is", "answer", "analyst", "question", "assume", "following"):
        assert word not in cleaned


def test_numbers_survive_and_lose_thousands_separators() -> None:
    assert clean_query("Was revenue 17,606 in 2022?") == "revenue 17606 2022"


def test_empty_and_all_noise_queries() -> None:
    assert clean_query("") == ""
    assert clean_query("Please answer the question.") == ""
