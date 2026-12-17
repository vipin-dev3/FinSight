"""Retrieval metrics and a bootstrap confidence interval."""

from __future__ import annotations

import random
from collections.abc import Sequence


def first_hit_rank(flags: Sequence[bool]) -> int | None:
    """1-based rank of the first ``True`` flag, or None if there is none."""
    for rank, flag in enumerate(flags, start=1):
        if flag:
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Share of questions whose first relevant chunk is within the top ``k``."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def reciprocal_ranks(ranks: Sequence[int | None], cutoff: int | None = None) -> list[float]:
    """1/rank per question (0 if no hit, or if the hit is beyond ``cutoff``)."""
    return [1.0 / r if r is not None and (cutoff is None or r <= cutoff) else 0.0 for r in ranks]


def mrr(ranks: Sequence[int | None], cutoff: int | None = None) -> float:
    """Mean reciprocal rank."""
    values = reciprocal_ranks(ranks, cutoff)
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(
    values: Sequence[float], *, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``values``."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    low = means[int((alpha / 2) * n_resamples)]
    high = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return (low, high)


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of ``a - b`` per question with a bootstrap interval (resampling questions).

    Use it to compare two retrievers on the SAME questions. If the interval excludes 0, the
    difference is unlikely to be noise; if it contains 0, it is not established.
    """
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    if not diffs:
        return (0.0, 0.0, 0.0)
    low, high = bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha, seed=seed)
    return (sum(diffs) / len(diffs), low, high)
