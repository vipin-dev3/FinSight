"""End-to-end ingestion test: fake SEC server -> parse -> chunk -> real Chroma index."""

from __future__ import annotations

from pathlib import Path

from finsight.ingestion.edgar import EdgarClient
from finsight.ingestion.indexer import VectorIndex
from finsight.ingestion.pipeline import ingest_filings, ingest_ticker

from .conftest import FakeSec, HashEmbedder
from .test_parser import wrapper_html


def build(tmp_path: Path, sec: FakeSec, embedder: HashEmbedder) -> tuple[EdgarClient, VectorIndex]:
    client = EdgarClient(
        "Test User test@example.com",
        tmp_path / "raw",
        http=sec.client(),
        min_interval_s=0,
        wait_initial_s=0,
    )
    return client, VectorIndex(tmp_path / "chroma", embedder)


def test_ingest_indexes_sections_with_metadata(
    tmp_path: Path, sec: FakeSec, embedder: HashEmbedder
) -> None:
    client, index = build(tmp_path, sec, embedder)
    stats = ingest_ticker("acme", years=2, client=client, index=index)

    assert stats.filings_processed == 2
    assert stats.filings_without_sections == 0
    assert stats.chunks_indexed == index.count() == 8  # 4 sections x 2 filings

    hits = index.search("semiconductor supply chain shortages", k=3, ticker="ACME")
    assert hits[0].metadata["section"] == "1A"
    assert hits[0].metadata["source_url"].startswith("https://www.sec.gov/Archives/")

    only_2023 = index.search("revenue", k=10, fiscal_year=2023)
    assert only_2023
    assert all(h.metadata["fiscal_year"] == 2023 for h in only_2023)


def test_ingest_is_idempotent_and_uses_cache(
    tmp_path: Path, sec: FakeSec, embedder: HashEmbedder
) -> None:
    client, index = build(tmp_path, sec, embedder)
    ingest_ticker("ACME", years=2, client=client, index=index)
    ingest_ticker("ACME", years=2, client=client, index=index)
    assert index.count() == 8
    assert len(sec.archive_requests()) == 2  # second run reads filings from disk


def test_wrapper_filing_indexes_annual_report_body(
    tmp_path: Path, sec: FakeSec, embedder: HashEmbedder
) -> None:
    sec.archive_html = wrapper_html()
    client, index = build(tmp_path, sec, embedder)
    stats = ingest_ticker("ACME", years=1, client=client, index=index)

    assert stats.wrapper_filings == 1
    hits = index.search("net interest income discussion", k=5, ticker="ACME", section="AR")
    assert hits
    assert all(h.metadata["section"] == "AR" for h in hits)


def test_ingest_filings_for_specific_fiscal_year(
    tmp_path: Path, sec: FakeSec, embedder: HashEmbedder
) -> None:
    client, index = build(tmp_path, sec, embedder)
    filings = client.list_10k_filings("ACME", fiscal_years={2019})
    stats = ingest_filings(filings, ticker="ACME", client=client, index=index)
    assert stats.filings_processed == 1
    hits = index.search("supply chain", k=10)
    assert hits
    assert all(h.metadata["fiscal_year"] == 2019 for h in hits)
