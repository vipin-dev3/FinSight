"""Manual retrieval check.

Usage:
    python scripts/search.py "main supply chain risks" --ticker AAPL --k 5
"""

from __future__ import annotations

import argparse

from finsight.config import get_settings
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex


def main() -> None:
    """Run one query against the local index and print the hits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--ticker")
    parser.add_argument("--year", type=int)
    parser.add_argument("--section")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--collection", default="filings")
    args = parser.parse_args()

    settings = get_settings()
    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )
    hits = index.search(
        args.query, k=args.k, ticker=args.ticker, fiscal_year=args.year, section=args.section
    )
    for rank, hit in enumerate(hits, start=1):
        meta = hit.metadata
        print(
            f"\n#{rank}  score={hit.score:.3f}  {meta['ticker']} FY{meta['fiscal_year']} "
            f"Item {meta['section']} ({meta['section_title']})"
        )
        print(f"    {hit.text[:300].replace(chr(10), ' ')}...")
        print(f"    source: {meta['source_url']}")


if __name__ == "__main__":
    main()
