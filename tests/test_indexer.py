"""Tests for the vector index (real Chroma, fake embedder)."""

from __future__ import annotations

from pathlib import Path

from finsight.ingestion.chunker import Chunk
from finsight.ingestion.indexer import VectorIndex

from .conftest import HashEmbedder


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    ticker: str = "ACME",
    year: int = 2024,
    section: str = "1A",
    accession: str = "acc",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        ticker=ticker,
        fiscal_year=year,
        section=section,
        section_title="Risk Factors",
        accession=accession,
        source_url="https://example.com",
        chunk_index=0,
    )


CHUNKS = [
    make_chunk("risk", "supplier disruption and supply chain shortages could harm delivery"),
    make_chunk("rev", "net revenue increased driven by growth in the asia segment", section="7"),
    make_chunk(
        "other",
        "supply chain suppliers shortages at a different company",
        ticker="OTHR",
        year=2023,
    ),
]


def make_index(tmp_path: Path, embedder: HashEmbedder) -> VectorIndex:
    index = VectorIndex(tmp_path / "chroma", embedder)
    index.upsert(CHUNKS)
    return index


def test_upsert_is_idempotent(tmp_path: Path, embedder: HashEmbedder) -> None:
    index = make_index(tmp_path, embedder)
    assert index.count() == 3
    index.upsert(CHUNKS)
    assert index.count() == 3


def test_search_returns_most_relevant_first(tmp_path: Path, embedder: HashEmbedder) -> None:
    hits = make_index(tmp_path, embedder).search("supply chain supplier disruption", k=2)
    assert hits[0].id in {"risk", "other"}
    assert "rev" not in [h.id for h in hits]
    assert hits[0].metadata["section"] in {"1A"}
    assert 0.0 < hits[0].score <= 1.0


def test_metadata_filters(tmp_path: Path, embedder: HashEmbedder) -> None:
    index = make_index(tmp_path, embedder)
    by_ticker = index.search("supply chain", k=5, ticker="OTHR")
    assert [h.id for h in by_ticker] == ["other"]
    combined = index.search("revenue", k=5, ticker="ACME", fiscal_year=2024, section="7")
    assert [h.id for h in combined] == ["rev"]
    assert index.search("revenue", k=5, ticker="ACME", fiscal_year=1999) == []


def test_empty_index_returns_no_hits(tmp_path: Path, embedder: HashEmbedder) -> None:
    assert VectorIndex(tmp_path / "empty", embedder).search("anything") == []


def test_delete_filing_removes_only_that_filings_chunks(
    tmp_path: Path, embedder: HashEmbedder
) -> None:
    index = VectorIndex(tmp_path / "chroma", embedder)
    index.upsert(
        [
            make_chunk("a1", "alpha text one", accession="A"),
            make_chunk("a2", "alpha text two", accession="A"),
            make_chunk("b1", "beta text one", accession="B"),
        ]
    )
    index.delete_filing("A")
    assert index.count() == 1
    assert [h.id for h in index.search("text", k=5)] == ["b1"]


def test_get_chunks_filters_and_pages_through_results(
    tmp_path: Path, embedder: HashEmbedder
) -> None:
    index = make_index(tmp_path, embedder)
    everything = index.get_chunks(batch_size=2)  # forces more than one page
    assert sorted(c.id for c in everything) == ["other", "rev", "risk"]
    only_acme = index.get_chunks(ticker="ACME", batch_size=2)
    assert sorted(c.id for c in only_acme) == ["rev", "risk"]
    assert index.get_chunks(ticker="ACME", fiscal_year=1999) == []
    assert everything[0].metadata["ticker"] in {"ACME", "OTHR"}
