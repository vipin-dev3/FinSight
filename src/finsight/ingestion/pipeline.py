"""End-to-end ingestion: EDGAR -> parse -> sections -> chunks -> vector index."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel

from finsight.ingestion.chunker import build_chunks
from finsight.ingestion.edgar import EdgarClient, Filing
from finsight.ingestion.indexer import VectorIndex
from finsight.ingestion.parser import DEFAULT_SECTIONS, html_to_text, select_sections

logger = logging.getLogger(__name__)


class IngestStats(BaseModel):
    """Summary of one ticker's ingestion run."""

    ticker: str
    filings_processed: int = 0
    chunks_indexed: int = 0
    filings_without_sections: int = 0
    wrapper_filings: int = 0


def ingest_filings(
    filings: Sequence[Filing],
    *,
    ticker: str,
    client: EdgarClient,
    index: VectorIndex,
    keep: frozenset[str] = DEFAULT_SECTIONS,
    max_words: int = 220,
    overlap_words: int = 40,
) -> IngestStats:
    """Download, parse, chunk and index the given filings.

    If a filing's items cannot be detected (unusual formatting), the whole document is
    indexed as one section named ``FULL`` so no filing is silently lost.
    """
    stats = IngestStats(ticker=ticker.upper())
    for filing in filings:
        path = client.download(filing)
        html = path.read_text(encoding="utf-8", errors="replace")
        text = html_to_text(html)
        sections, used_wrapper = select_sections(text, keep)
        if used_wrapper:
            stats.wrapper_filings += 1
            logger.info("%s has a wrapper layout; indexing body as AR.", filing.accession)
        if not sections:
            logger.warning("No items detected in %s; indexing full text.", filing.accession)
            sections = {"FULL": text}
            stats.filings_without_sections += 1
        chunks = build_chunks(filing, sections, max_words=max_words, overlap_words=overlap_words)
        index.delete_filing(filing.accession)  # re-ingesting replaces old chunks exactly
        stats.chunks_indexed += index.upsert(chunks)
        stats.filings_processed += 1
        logger.info(
            "%s FY%d: %d chunks from sections %s",
            filing.ticker,
            filing.fiscal_year,
            len(chunks),
            sorted(sections),
        )
    return stats


def ingest_ticker(
    ticker: str,
    *,
    years: int,
    client: EdgarClient,
    index: VectorIndex,
    keep: frozenset[str] = DEFAULT_SECTIONS,
    max_words: int = 220,
    overlap_words: int = 40,
) -> IngestStats:
    """Index the latest ``years`` 10-K filings of ``ticker``."""
    filings = client.list_10k_filings(ticker, limit=years)
    return ingest_filings(
        filings,
        ticker=ticker,
        client=client,
        index=index,
        keep=keep,
        max_words=max_words,
        overlap_words=overlap_words,
    )
