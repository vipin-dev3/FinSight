"""Tests for retrieval metrics."""

from __future__ import annotations

import pytest

from finsight.eval.metrics import (
    bootstrap_ci,
    first_hit_rank,
    mrr,
    recall_at_k,
    reciprocal_ranks,
)


def test_first_hit_rank() -> None:
    assert first_hit_rank([False, False, True, True]) == 3
    assert first_hit_rank([False, False]) is None
    assert first_hit_rank([]) is None


def test_recall_at_k() -> None:
    ranks = [1, 3, None, 10]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.5
    assert recall_at_k(ranks, 10) == 0.75
    assert recall_at_k([], 5) == 0.0


def test_mrr_and_cutoff() -> None:
    ranks = [1, 2, None, 10]
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.1) / 4)
    assert mrr(ranks, cutoff=5) == pytest.approx((1 + 0.5) / 4)
    assert reciprocal_ranks([None], None) == [0.0]


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible() -> None:
    values = [1.0] * 30 + [0.0] * 70
    low, high = bootstrap_ci(values, seed=1)
    assert low < 0.3 < high
    assert bootstrap_ci(values, seed=1) == (low, high)
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)
