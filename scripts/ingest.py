"""Ingest recent 10-K filings into the local vector index.

Usage:
    python scripts/ingest.py --tickers AAPL MSFT --years 3
"""

from __future__ import annotations

import argparse
import logging

from finsight.config import get_settings
from finsight.ingestion.edgar import EdgarClient
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.ingestion.pipeline import ingest_ticker

# Placeholders: replace with the 5 companies you chose (see the handout for how to pick).
DEFAULT_TICKERS = ["AAPL", "MSFT", "JPM", "JNJ", "XOM"]


def main() -> None:
    """Parse arguments and run ingestion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--years", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    client = EdgarClient(settings.sec_user_agent, settings.data_dir / "raw")
    index = VectorIndex(
        settings.data_dir / "chroma", SentenceTransformerEmbedder(settings.embedding_model)
    )
    for ticker in args.tickers:
        print(ingest_ticker(ticker, years=args.years, client=client, index=index))
    print(f"Index now holds {index.count()} chunks.")


if __name__ == "__main__":
    main()
