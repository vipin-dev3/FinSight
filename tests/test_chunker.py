"""Tests for chunking and chunk metadata."""

from __future__ import annotations

import pytest

from finsight.ingestion.chunker import build_chunks, build_section_chunks, chunk_text
from finsight.ingestion.edgar import Filing

FILING = Filing(
    ticker="ACME",
    cik=1234567,
    accession="0001234567-24-000005",
    form="10-K",
    filing_date="2024-02-20",
    period_end="2023-12-31",
    primary_document="acme-10k-2023.htm",
)


def test_paragraphs_are_packed_without_splitting() -> None:
    assert chunk_text("a b c\nd e f\ng h i", max_words=6, overlap_words=2) == [
        "a b c\nd e f",
        "g h i",
    ]


def test_long_paragraph_is_split_with_overlap() -> None:
    long_paragraph = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(long_paragraph, max_words=100, overlap_words=20)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 100 for c in chunks)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]


def test_no_chunk_exceeds_max_words() -> None:
    text = "\n".join(" ".join(f"x{i}" for i in range(n)) for n in (30, 90, 250, 10, 60))
    assert all(len(c.split()) <= 100 for c in chunk_text(text, max_words=100, overlap_words=10))


def test_empty_text() -> None:
    assert chunk_text("") == []
    assert chunk_text("\n  \n") == []


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("x", max_words=5, overlap_words=5)


def test_build_chunks_metadata_and_ids() -> None:
    body = "Item 1A. Risk Factors\n" + " ".join(["supply"] * 30)
    chunks = build_chunks(FILING, {"1A": body})
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == "0001234567-24-000005:1A:0"
    assert chunk.metadata() == {
        "ticker": "ACME",
        "fiscal_year": 2023,
        "section": "1A",
        "section_title": "Risk Factors",
        "accession": "0001234567-24-000005",
        "source_url": (
            "https://www.sec.gov/Archives/edgar/data/1234567/000123456724000005/acme-10k-2023.htm"
        ),
        "chunk_index": 0,
    }


def test_build_chunks_drops_tiny_chunks() -> None:
    assert build_chunks(FILING, {"1": "Item 1. Business"}) == []


def test_build_section_chunks_matches_build_chunks() -> None:
    body = "Item 1A. Risk Factors\n" + " ".join(["supply"] * 30)
    from_filing = build_chunks(FILING, {"1A": body})
    from_metadata = build_section_chunks(
        {"1A": body},
        ticker=FILING.ticker,
        fiscal_year=FILING.fiscal_year,
        accession=FILING.accession,
        source_url=FILING.url,
    )
    assert from_filing == from_metadata


def test_cover_chunks_get_a_readable_title() -> None:
    chunks = build_section_chunks(
        {"COVER": " ".join(["registrant"] * 30)},
        ticker="ACME",
        fiscal_year=2023,
        accession="acc",
        source_url="https://example.com",
    )
    assert chunks[0].section == "COVER" and chunks[0].section_title == "Cover page"
    assert chunks[0].id == "acc:COVER:0"
