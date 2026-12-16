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


GLUED_EVIDENCE = (
    "ConsolidatedBalanceSheets AtDecember31, Inmillions,exceptpershareamounts 2018 2017 "
    "Assets: Cashandcashequivalents $ 4,059 $ 1,696 Investments 2,522 3,002"
)
SPACED_CHUNK = (
    "Consolidated Balance Sheets At December 31, In millions, except per share amounts 2018 2017 "
    "Assets: Cash and cash equivalents | $4,059 | $1,696 Investments | 2,522 | 3,002 "
    "Trade receivables | 19,617 | 17,631"
)


def test_glued_pdf_words_still_match_spaced_html_words() -> None:
    evidence = Fingerprint.from_text(GLUED_EVIDENCE)
    chunk = Fingerprint.from_text(SPACED_CHUNK)
    value = overlap(evidence, chunk)
    assert value.fraction < 0.5  # word 3-grams fail on glued words ...
    assert value.char_fraction > 0.9  # ... character windows do not
    assert is_hit(value)
    assert coverage(evidence, [chunk]) > 0.9


def test_character_matching_does_not_make_unrelated_text_match() -> None:
    value = overlap(Fingerprint.from_text(GLUED_EVIDENCE), Fingerprint.from_text(UNRELATED))
    assert value.char_fraction < 0.05
    assert not is_hit(value)


def test_squash() -> None:
    from finsight.textutil import squash

    assert squash("Cash and cash equivalents | $4,059") == "cashandcashequivalents4059"
    assert squash("Cashandcashequivalents $ 4,059") == "cashandcashequivalents4059"
