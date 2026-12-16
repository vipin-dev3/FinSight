"""Add sections to an existing index WITHOUT re-embedding anything else.

Parses the cached filings (no network), builds chunks only for the requested sections and upserts
them (ids are deterministic, so running it twice is harmless). Metadata is copied from the chunks
already stored for each filing.

Usage:
    python scripts/backfill_sections.py --collection financebench
    python scripts/backfill_sections.py --collection filings
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finsight.config import get_settings
from finsight.ingestion.chunker import build_section_chunks
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.ingestion.parser import html_to_text, select_sections


def main() -> None:
    """Backfill the requested sections for every filing in a collection."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--sections", nargs="+", default=["COVER", "2", "3", "5"])
    parser.add_argument("--raw-dir", default=str(settings.data_dir / "raw"))
    args = parser.parse_args()

    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )
    before = index.count()
    metadata_by_accession = {}
    for chunk in index.get_chunks():
        metadata_by_accession.setdefault(str(chunk.metadata["accession"]), chunk.metadata)

    wanted = frozenset(args.sections)
    added = 0
    for accession, meta in sorted(metadata_by_accession.items()):
        path = Path(args.raw_dir) / str(meta["ticker"]) / f"{accession}.html"
        if not path.exists():
            print(f"skip {accession}: {path} not found")
            continue
        text = html_to_text(path.read_text(encoding="utf-8", errors="replace"))
        sections, _ = select_sections(text, wanted)
        sections = {k: v for k, v in sections.items() if k in wanted}
        chunks = build_section_chunks(
            sections,
            ticker=str(meta["ticker"]),
            fiscal_year=int(meta["fiscal_year"]),
            accession=accession,
            source_url=str(meta["source_url"]),
        )
        index.upsert(chunks)
        added += len(chunks)
        counts = {k: sum(1 for c in chunks if c.section == k) for k in sections}
        print(f"{meta['ticker']} FY{meta['fiscal_year']} {accession}: {counts}")
    print(f"Collection {args.collection}: {before} -> {index.count()} chunks (upserted {added}).")


if __name__ == "__main__":
    main()
