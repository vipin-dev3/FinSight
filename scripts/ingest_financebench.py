"""Ingest the 10-K filings that FinanceBench questions refer to into a separate collection.

Usage:
    python scripts/ingest_financebench.py --dry-run        # only resolve filings on EDGAR
    python scripts/ingest_financebench.py                   # download, parse, embed, index

Resumable: downloads are cached on disk and indexing is idempotent.
"""

from __future__ import annotations

import argparse
import json
import logging

from finsight.benchmark.financebench import (
    load_company_map,
    read_jsonl,
    resolve_companies,
    tenk_docs_with_questions,
)
from finsight.config import get_settings
from finsight.ingestion.edgar import EdgarClient
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.ingestion.pipeline import ingest_filings


def main() -> None:
    """Resolve each needed 10-K on EDGAR, then (unless --dry-run) ingest it."""
    settings = get_settings()
    bench_dir = settings.data_dir / "financebench"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(bench_dir / "financebench_open_source.jsonl"))
    parser.add_argument(
        "--documents", default=str(bench_dir / "financebench_document_information.jsonl")
    )
    parser.add_argument("--company-map", default="eval/financebench_company_map.json")
    parser.add_argument("--collection", default="financebench")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="+", help="doc_names to process (default: all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    docs = tenk_docs_with_questions(read_jsonl(args.questions), read_jsonl(args.documents))
    if args.only:
        docs = [d for d in docs if d.doc_name in set(args.only)]
    companies = resolve_companies(docs, load_company_map(args.company_map))
    print(f"{len(docs)} 10-K documents, {sum(d.n_questions for d in docs)} questions.")

    client = EdgarClient(settings.sec_user_agent, settings.data_dir / "raw")
    index = None
    if not args.dry_run:
        index = VectorIndex(
            settings.data_dir / "chroma",
            SentenceTransformerEmbedder(settings.embedding_model),
            collection=args.collection,
        )

    report: list[dict[str, object]] = []
    for doc in docs:
        ref = companies[doc.company]
        filings = client.list_10k_filings(ref.ticker, fiscal_years={doc.fiscal_year}, cik=ref.cik)
        row: dict[str, object] = {
            "doc_name": doc.doc_name,
            "ticker": ref.ticker,
            "fiscal_year": doc.fiscal_year,
            "questions": doc.n_questions,
            "found": [f.accession for f in filings],
            "period_end": [f.period_end for f in filings],
        }
        if not filings:
            print(f"NOT FOUND  {doc.doc_name}")
        elif index is None:
            first = filings[0]
            print(f"found      {doc.doc_name} -> {first.accession} period {first.period_end}")
        else:
            stats = ingest_filings(filings, ticker=ref.ticker, client=client, index=index)
            row.update(stats.model_dump())
            print(f"ingested   {doc.doc_name}: {stats.model_dump()}")
        report.append(row)

    name = "resolve_report.json" if args.dry_run else "ingest_report.json"
    out = bench_dir / (f"partial_{name}" if args.only else name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    missing = [r["doc_name"] for r in report if not r["found"]]
    print(f"Done. Not found on EDGAR: {missing or 'none'}. Report: {out}")


if __name__ == "__main__":
    main()
