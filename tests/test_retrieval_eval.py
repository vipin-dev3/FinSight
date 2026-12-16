"""Tests for the evaluation loop with fake retrievers."""

from __future__ import annotations

from finsight.eval.retrieval_eval import EvalQuestion, evaluate
from finsight.retrieval.types import SearchHit

GOLD_TEXT = "net interest income increased driven by higher markets net interest income"
FILLER = "unrelated discussion about properties legal proceedings and mine safety disclosures"


def make_hit(doc_id: str, text: str) -> SearchHit:
    return SearchHit(id=doc_id, text=text, score=1.0, metadata={})


class ScriptedRetriever:
    """Returns the scripted hits per question text and records the filters it was given."""

    def __init__(self, script: dict[str, list[SearchHit]]) -> None:
        self.script = script
        self.calls: list[dict[str, object]] = []

    def search(self, query: str, k: int = 5, **filters: object) -> list[SearchHit]:
        self.calls.append({"query": query, "k": k, **filters})
        return self.script[query][:k]


QUESTIONS = [
    EvalQuestion("q1", "what drove net interest income", "JPM", 2022, (GOLD_TEXT,)),
    EvalQuestion(
        "q2", "what are the risks", "JPM", 2022, ("totally different evidence about risk",)
    ),
    EvalQuestion("q3", "something else entirely", "JPM", 2022, (GOLD_TEXT,)),
]


def scripted() -> ScriptedRetriever:
    return ScriptedRetriever(
        {
            "what drove net interest income": [make_hit("a", FILLER), make_hit("b", GOLD_TEXT)],
            "what are the risks": [make_hit("c", FILLER)],
            "something else entirely": [make_hit("d", GOLD_TEXT)],
        }
    )


def test_ranks_recall_and_mrr() -> None:
    result = evaluate(QUESTIONS, scripted(), ks=(1, 3))
    assert result.ranks == {"q1": 2, "q2": None, "q3": 1}
    assert result.recall[1] == 1 / 3
    assert result.recall[3] == 2 / 3
    assert abs(result.mrr - (0.5 + 0 + 1.0) / 3) < 1e-9
    assert result.n == 3


def test_filing_setting_passes_ticker_and_year_and_open_setting_does_not() -> None:
    retriever = scripted()
    evaluate(QUESTIONS[:1], retriever, ks=(3,), filter_to_filing=True)
    assert retriever.calls[0]["ticker"] == "JPM" and retriever.calls[0]["fiscal_year"] == 2022
    retriever = scripted()
    evaluate(QUESTIONS[:1], retriever, ks=(3,), filter_to_filing=False)
    assert retriever.calls[0]["ticker"] is None and retriever.calls[0]["fiscal_year"] is None


def test_asks_for_the_deepest_cutoff() -> None:
    retriever = scripted()
    evaluate(QUESTIONS[:1], retriever, ks=(1, 5, 20))
    assert retriever.calls[0]["k"] == 20


def test_result_is_json_friendly() -> None:
    data = evaluate(QUESTIONS, scripted(), ks=(1, 3)).to_dict()
    assert set(data) == {"n", "recall", "recall_ci", "mrr", "mrr_ci", "ranks"}
    assert data["recall"]["3"] == 2 / 3
