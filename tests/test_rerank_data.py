"""Tests for training-data helpers (no LLM, no model, no index needed)."""

from __future__ import annotations

import random
import string

from finsight.eval.matching import Fingerprint
from finsight.rerank.data import (
    build_prompt,
    copies_passage,
    filter_questions,
    is_contaminated,
    is_validation,
    mine_negatives,
    parse_questions,
    sample_chunks,
)
from finsight.retrieval.types import SearchHit


def words(n: int, seed: int) -> str:
    """n distinct random 8-letter words: texts built from different seeds share no text."""
    rng = random.Random(seed)
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=8)) for _ in range(n))


def chunk(
    chunk_id: str, text: str, *, section: str = "7", index: int = 0, acc: str = "A"
) -> SearchHit:
    return SearchHit(
        id=chunk_id,
        text=text,
        score=0.0,
        metadata={"section": section, "chunk_index": index, "accession": acc},
    )


def test_build_prompt_contains_company_year_section_and_passage() -> None:
    messages = build_prompt("Apple", 2023, "Risk Factors", "THE PASSAGE TEXT")
    assert [m.role for m in messages] == ["system", "user"]
    user = messages[1].content
    for expected in ("Apple", "2023", "Risk Factors", "THE PASSAGE TEXT"):
        assert expected in user
    assert '"questions"' in user  # the JSON shape is spelled out


def test_parse_questions_handles_fences_and_noise() -> None:
    raw = (
        'Sure!\n```json\n{"questions": [{"type": "Specific", "question": "What?"}, 5, '
        '{"x": 1}]}\n```'
    )
    assert parse_questions(raw) == [{"type": "specific", "question": "What?"}]


def test_parse_questions_rejects_garbage() -> None:
    assert parse_questions("no json here") == []
    assert parse_questions("{not valid json}") == []
    assert parse_questions('{"questions": "oops"}') == []
    assert parse_questions("[1, 2, 3]") == []


def test_copies_passage_detects_long_verbatim_runs_only() -> None:
    passage = "net interest income increased driven by higher markets net interest income balances"
    assert copies_passage("What drove net interest income increased driven by higher?", passage)
    assert not copies_passage("Why did the bank earn more on its loans last year?", passage)
    assert not copies_passage("Short?", passage)


def test_filter_questions() -> None:
    passage = "the company repurchased shares under its existing authorization during the year"
    items = [
        {"type": "a", "question": "How many shares did Apple buy back in 2023?"},
        {"type": "a", "question": "how many shares did apple buy back in 2023?"},  # duplicate
        {"type": "b", "question": "No question mark here at all"},
        {"type": "c", "question": "Too short?"},
        {
            "type": "d",
            "question": "Why the company repurchased shares under its existing authorization?",
        },
    ]
    kept = filter_questions(items, passage)
    assert [i["question"] for i in kept] == ["How many shares did Apple buy back in 2023?"]


def test_sample_chunks_follows_quotas_and_is_deterministic() -> None:
    pool = [chunk(f"r{i}", words(70, i), section="1A") for i in range(30)]
    pool += [chunk(f"m{i}", words(70, 100 + i), section="7") for i in range(30)]
    pool += [chunk("short", "too few words", section="7")]
    quotas = {"1A": 0.5, "7": 0.5}
    first = sample_chunks(pool, 10, quotas=quotas, seed=1)
    assert len(first) == 10 and "short" not in {c.id for c in first}
    assert sum(c.metadata["section"] == "1A" for c in first) == 5
    again = sample_chunks(pool, 10, quotas=quotas, seed=1)
    assert [c.id for c in first] == [c.id for c in again]


def test_sample_chunks_refills_when_a_section_is_short() -> None:
    pool = [chunk(f"r{i}", words(70, i), section="1A") for i in range(2)]
    pool += [chunk(f"m{i}", words(70, 100 + i), section="7") for i in range(20)]
    sample = sample_chunks(pool, 10, quotas={"1A": 0.5, "7": 0.5}, seed=1)
    assert len(sample) == 10


def test_contamination_detects_overlap_in_both_directions() -> None:
    gold_text = words(80, 1)
    gold = [Fingerprint.from_text(gold_text)]
    containing = Fingerprint.from_text("intro " + gold_text + " outro")
    inside = Fingerprint.from_text(" ".join(gold_text.split()[:60]))
    unrelated = Fingerprint.from_text(words(80, 2))
    assert is_contaminated(containing, gold)
    assert is_contaminated(inside, gold)
    assert not is_contaminated(unrelated, gold)


def test_mine_negatives_excludes_positive_neighbours_duplicates_and_top_ranks() -> None:
    positive = chunk("pos", words(60, 1), index=5)
    candidates = [
        chunk("neighbour", words(60, 2), index=6),
        chunk("dup", positive.text + " extra"),
        chunk("pos", positive.text, index=5),
    ] + [chunk(f"n{i}", words(60, 10 + i), index=20 + i) for i in range(8)]
    negatives = mine_negatives(candidates, positive, rng=random.Random(0), k=4, skip_top=2)
    ids = {n.id for n in negatives}
    assert len(negatives) == 4
    assert not ids & {"pos", "neighbour", "dup", "n0", "n1"}
    again = mine_negatives(candidates, positive, rng=random.Random(0), k=4, skip_top=2)
    assert [n.id for n in again] == [n.id for n in negatives]


def test_mine_negatives_returns_fewer_when_the_pool_is_small() -> None:
    positive = chunk("pos", words(60, 1))
    candidates = [chunk(f"n{i}", words(60, 10 + i), index=20 + i) for i in range(3)]
    assert len(mine_negatives(candidates, positive, rng=random.Random(0), k=4, skip_top=2)) == 1


def test_is_validation_is_deterministic_and_roughly_the_requested_share() -> None:
    accessions = [f"0000{i:06d}-24-000001" for i in range(400)]
    flags = [is_validation(a) for a in accessions]
    assert flags == [is_validation(a) for a in accessions]
    assert 0.08 < sum(flags) / len(flags) < 0.22
