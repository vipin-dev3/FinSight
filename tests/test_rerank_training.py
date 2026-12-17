"""Tests for the pure parts of reranker training (pairs, batches, metrics)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from finsight.rerank.training import (
    Pair,
    group_top1,
    iter_batches,
    label_balance,
    read_pairs,
)

PAIRS = [
    Pair("q1", "query one", "right answer", 1),
    Pair("q1", "query one", "wrong a", 0),
    Pair("q1", "query one", "wrong b", 0),
    Pair("q2", "query two", "right answer two", 1),
    Pair("q2", "query two", "wrong c", 0),
]


def test_read_pairs(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"group": p.group, "query": p.query, "passage": p.passage, "label": p.label} for p in PAIRS
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    assert read_pairs(path) == PAIRS


def test_batches_cover_every_pair_once_and_are_reproducible() -> None:
    batches = list(iter_batches(PAIRS, 2, random.Random(3)))
    flat = [p for batch in batches for p in batch]
    assert sorted(flat, key=lambda p: p.passage) == sorted(PAIRS, key=lambda p: p.passage)
    assert [len(b) for b in batches] == [2, 2, 1]
    assert batches == list(iter_batches(PAIRS, 2, random.Random(3)))


def test_group_top1() -> None:
    perfect = [2.0, 0.1, 0.2, 3.0, 1.0]
    assert group_top1(PAIRS, perfect) == 1.0
    one_wrong = [2.0, 0.1, 0.2, 0.5, 1.0]  # q2: the negative scores higher
    assert group_top1(PAIRS, one_wrong) == 0.5
    assert group_top1([], []) == 0.0


def test_label_balance() -> None:
    assert label_balance(PAIRS) == {"pairs": 5, "questions": 2, "positives": 2, "negatives": 3}


def test_group_top1_requires_equal_lengths() -> None:
    with pytest.raises(ValueError):
        group_top1(PAIRS, [1.0])
