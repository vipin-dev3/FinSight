"""Smoke test for the cross-encoder: a relevant passage must outscore an irrelevant one.

Usage:
    python scripts/smoke_reranker.py [model-name-or-directory]
Downloads the model on first use (about 90 MB).
"""

from __future__ import annotations

import sys
import time

from finsight.rerank.scorer import CrossEncoderScorer

QUERY = "What were Apple's total net sales in fiscal 2022?"
PASSAGES = [
    "Total net sales | $394,328 | $365,817 | $274,515 Cost of sales | 223,546 | 212,981",
    (
        "The Company is subject to various legal proceedings and claims that arise in the "
        "ordinary course."
    ),
]


def main() -> None:
    """Score two passages and check the order."""
    scorer = CrossEncoderScorer(*sys.argv[1:2])
    start = time.perf_counter()
    scores = scorer.score(QUERY, PASSAGES)
    print(f"scores: {scores}  ({time.perf_counter() - start:.2f}s including model load)")
    start = time.perf_counter()
    scorer.score(QUERY, PASSAGES * 25)
    print(f"50 passages: {time.perf_counter() - start:.2f}s")
    assert scores[0] > scores[1], "the relevant passage should score higher"
    print("OK")


if __name__ == "__main__":
    main()
