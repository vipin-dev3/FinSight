"""Evidence coverage gate: is each question's gold evidence present in the indexed filing?

Usage:
    python scripts/check_evidence_coverage.py
Writes eval/coverage_report.json. Run it before any retrieval evaluation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from finsight.benchmark.financebench import (
    BenchQuestion,
    build_doc_refs,
    load_company_map,
    load_exclusions,
    load_questions,
    read_jsonl,
    resolve_companies,
    tenk_docs_with_questions,
)
from finsight.config import get_settings
from finsight.eval.matching import Fingerprint, coverage, overlap
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex


def main() -> None:
    """Classify every 10-K question as covered, partial or missing."""
    settings = get_settings()
    bench = settings.data_dir / "financebench"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(bench / "financebench_open_source.jsonl"))
    documents = bench / "financebench_document_information.jsonl"
    parser.add_argument("--documents", default=str(documents))
    parser.add_argument("--company-map", default="eval/financebench_company_map.json")
    parser.add_argument("--exclusions", default="eval/financebench_exclusions.json")
    parser.add_argument("--collection", default="financebench")
    parser.add_argument("--out", default="eval/coverage_report.json")
    parser.add_argument("--covered", type=float, default=0.8, help="coverage for status covered")
    parser.add_argument("--partial", type=float, default=0.5, help="coverage for status partial")
    args = parser.parse_args()

    docs = tenk_docs_with_questions(read_jsonl(args.questions), read_jsonl(args.documents))
    refs = build_doc_refs(docs, resolve_companies(docs, load_company_map(args.company_map)))
    exclusions = load_exclusions(args.exclusions)
    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )

    by_doc: dict[str, list[BenchQuestion]] = defaultdict(list)
    for q in load_questions(args.questions):
        if q.doc_name in refs:  # skip questions about 10-Q, 8-K and earnings documents
            by_doc[q.doc_name].append(q)

    rows: list[dict[str, Any]] = []
    for doc_name, questions in by_doc.items():
        ref = refs[doc_name]
        chunks = index.get_chunks(ticker=ref.ticker, fiscal_year=ref.fiscal_year)
        # One filing at a time: character fingerprints of all filings would not fit in memory.
        chunk_fps = [
            (str(c.metadata.get("section")), Fingerprint.from_text(c.text)) for c in chunks
        ]
        for q in questions:
            items: list[dict[str, Any]] = []
            for ev in q.evidence:
                fp = Fingerprint.from_text(ev.text)
                best_fraction, best_section = 0.0, ""
                for section, chunk_fp in chunk_fps:
                    value = overlap(fp, chunk_fp)
                    score = max(value.fraction, value.char_fraction)
                    if score > best_fraction:
                        best_fraction, best_section = score, section
                items.append(
                    {
                        "coverage": round(coverage(fp, (c for _, c in chunk_fps)), 3),
                        "best_chunk_fraction": round(best_fraction, 3),
                        "best_chunk_section": best_section,
                        "preview": ev.text[:160].replace("\n", " "),
                    }
                )
            best = max((i["coverage"] for i in items), default=0.0)
            if best >= args.covered:
                status = "covered"
            elif best >= args.partial:
                status = "partial"
            else:
                status = "missing"
            rows.append(
                {
                    "id": q.id,
                    "doc_name": q.doc_name,
                    "n_chunks": len(chunk_fps),
                    "status": status,
                    "coverage": best,
                    "excluded": q.doc_name in exclusions,
                    "items": items,
                }
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    counts = Counter(str(r["status"]) for r in rows)
    print(f"{len(rows)} questions: {dict(counts)}  (report: {args.out})")
    for row in rows:
        if row["status"] == "covered":
            continue
        tag = " [excluded]" if row["excluded"] else ""
        print(f"\n{str(row['status']).upper()}{tag}  {row['id']}  {row['doc_name']}")
        print(f"   coverage={row['coverage']}  chunks in filing={row['n_chunks']}")
        for item in row["items"]:
            print(
                f"   {item['coverage']:.2f} (best chunk {item['best_chunk_fraction']:.2f} "
                f"in item {item['best_chunk_section']}): {item['preview']}"
            )


if __name__ == "__main__":
    main()
