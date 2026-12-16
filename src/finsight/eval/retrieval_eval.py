"""Evaluate a retriever on questions with gold evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from finsight.eval.matching import Fingerprint, is_hit, overlap
from finsight.eval.metrics import bootstrap_ci, first_hit_rank, recall_at_k, reciprocal_ranks
from finsight.retrieval.types import Retriever


@dataclass(frozen=True)
class EvalQuestion:
    """A question, the filing it is about, and its gold evidence texts."""

    id: str
    question: str
    ticker: str
    fiscal_year: int
    evidence: tuple[str, ...]


@dataclass
class RetrievalResult:
    """Metrics for one retriever."""

    n: int
    ks: tuple[int, ...]
    recall: dict[int, float] = field(default_factory=dict)
    recall_ci: dict[int, tuple[float, float]] = field(default_factory=dict)
    mrr: float = 0.0
    mrr_ci: tuple[float, float] = (0.0, 0.0)
    ranks: dict[str, int | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {
            "n": self.n,
            "recall": {str(k): v for k, v in self.recall.items()},
            "recall_ci": {str(k): list(v) for k, v in self.recall_ci.items()},
            "mrr": self.mrr,
            "mrr_ci": list(self.mrr_ci),
            "ranks": self.ranks,
        }


def evaluate(
    questions: Sequence[EvalQuestion],
    retriever: Retriever,
    *,
    ks: Sequence[int] = (1, 3, 5, 10, 20),
    filter_to_filing: bool = True,
) -> RetrievalResult:
    """Run every question through ``retriever`` and score the ranked chunks.

    Args:
        questions: Questions with gold evidence.
        retriever: Anything with a ``search`` method.
        ks: Cut-offs for recall@k. The retriever is asked for ``max(ks)`` chunks.
        filter_to_filing: If True, restrict search to the question's own filing (ticker and
            fiscal year known). If False, search the whole collection ("open" setting).
    """
    depth = max(ks)
    ranks: dict[str, int | None] = {}
    for q in questions:
        gold = [Fingerprint.from_text(text) for text in q.evidence]
        hits = retriever.search(
            q.question,
            depth,
            ticker=q.ticker if filter_to_filing else None,
            fiscal_year=q.fiscal_year if filter_to_filing else None,
        )
        flags = [any(is_hit(overlap(g, Fingerprint.from_text(h.text))) for g in gold) for h in hits]
        ranks[q.id] = first_hit_rank(flags)

    values = list(ranks.values())
    result = RetrievalResult(n=len(values), ks=tuple(ks), ranks=ranks)
    for k in ks:
        result.recall[k] = recall_at_k(values, k)
        indicator = [1.0 if r is not None and r <= k else 0.0 for r in values]
        result.recall_ci[k] = bootstrap_ci(indicator)
    rr = reciprocal_ranks(values, depth)
    result.mrr = sum(rr) / len(rr) if rr else 0.0
    result.mrr_ci = bootstrap_ci(rr)
    return result
