"""Tests for tokenising and evidence matching."""

from __future__ import annotations

from finsight.eval.matching import Fingerprint, coverage, is_hit, overlap
from finsight.textutil import tokenize

PDF_EVIDENCE = (
    "Apple Inc. CONSOLIDATED STATEMENTS OF OPERATIONS (In millions) "
    "Net sales: Products $ 298,085 Services 78,129 Total net sales 376,214 "
    "Cost of sales: Products 189,282 Services 20,715"
)
HTML_CHUNK = (
    "Apple Inc. CONSOLIDATED STATEMENTS OF OPERATIONS (In millions, except number of shares) "
    "Net sales: Products | $298,085 Services | 78,129 Total net sales | 376,214 "
    "Cost of sales: Products | 189,282 Services | 20,715 Total cost of sales | 210,000"
)
UNRELATED = (
    "The Company relies on a limited number of suppliers for components, and shortages "
    "could harm its ability to deliver products on time to customers around the world."
)


def test_tokenize_removes_separators_and_symbols() -> None:
    assert tokenize("Net sales | $4,200 | (120) | 14.5%") == ["net", "sales", "4200", "120", "14.5"]
    assert tokenize("1,234,567") == ["1234567"]


def test_pdf_and_html_text_of_the_same_table_overlap_strongly() -> None:
    value = overlap(Fingerprint.from_text(PDF_EVIDENCE), Fingerprint.from_text(HTML_CHUNK))
    assert value.fraction > 0.6
    assert value.numeric_fraction == 1.0
    assert is_hit(value)


def test_unrelated_chunk_is_not_a_hit() -> None:
    value = overlap(Fingerprint.from_text(PDF_EVIDENCE), Fingerprint.from_text(UNRELATED))
    assert value.fraction < 0.1
    assert not is_hit(value)


def test_years_are_not_significant_numbers() -> None:
    fp = Fingerprint.from_text("In fiscal 2022 and 2021 revenue was 4,200 and 3,890")
    assert fp.numbers == {"4200", "3890"}


def test_long_evidence_spanning_chunks_counts_for_a_chunk_inside_it() -> None:
    words = [f"term{i}" for i in range(400)]
    evidence = Fingerprint.from_text(" ".join(words))
    inside = Fingerprint.from_text(" ".join(words[100:200]))  # a chunk lying inside the evidence
    value = overlap(evidence, inside)
    assert value.fraction < 0.5
    assert value.shared >= 30
    assert is_hit(value)


def test_number_heavy_table_evidence_matches_on_numbers() -> None:
    evidence = Fingerprint.from_text("alpha 1111 2222 3333 4444 5555")
    chunk = Fingerprint.from_text("different words entirely 5555 4444 3333 2222 1111 here")
    value = overlap(evidence, chunk)
    assert value.fraction < 0.5
    assert is_hit(value)


def test_coverage_uses_the_union_of_chunks() -> None:
    evidence = Fingerprint.from_text("one two three four five six seven eight")
    first = Fingerprint.from_text("one two three four five")
    second = Fingerprint.from_text("four five six seven eight")
    assert coverage(evidence, [first]) < 1.0
    assert coverage(evidence, [first, second]) == 1.0
    assert coverage(evidence, []) == 0.0
