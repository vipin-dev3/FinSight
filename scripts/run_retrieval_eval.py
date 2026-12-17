"""Evaluate dense, BM25 and hybrid retrieval on the FinanceBench 10-K questions.

Usage:
    python scripts/run_retrieval_eval.py --split dev     # tune choices on the dev half only
    python scripts/run_retrieval_eval.py --split test    # report on the held-out half, once
    python scripts/run_retrieval_eval.py --setting open  # search all filings
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finsight.benchmark.financebench import (
    build_doc_refs,
    load_company_map,
    load_exclusions,
    load_questions,
    read_jsonl,
    resolve_companies,
    tenk_docs_with_questions,
)
from finsight.config import get_settings
from finsight.eval.metrics import paired_bootstrap
from finsight.eval.retrieval_eval import EvalQuestion, evaluate, split_questions
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.rerank.retriever import RerankingRetriever
from finsight.rerank.scorer import CrossEncoderScorer
from finsight.retrieval.query import clean_query
from finsight.retrieval.retrievers import Bm25Retriever, HybridRetriever
from finsight.retrieval.types import Retriever


def main() -> None:
    """Score each retriever and save the results as JSON plus a printed table."""
    settings = get_settings()
    bench = settings.data_dir / "financebench"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=str(bench / "financebench_open_source.jsonl"))
    documents = bench / "financebench_document_information.jsonl"
    parser.add_argument("--documents", default=str(documents))
    parser.add_argument("--company-map", default="eval/financebench_company_map.json")
    parser.add_argument("--exclusions", default="eval/financebench_exclusions.json")
    parser.add_argument("--coverage", default="eval/coverage_report.json")
    parser.add_argument("--include-uncovered", action="store_true")
    parser.add_argument("--collection", default="financebench")
    parser.add_argument("--setting", choices=["filing", "open"], default="filing")
    default_retrievers = [
        "dense",
        "bm25",
        "bm25_clean",
        "hybrid",
        "hybrid_clean",
        "hybrid_clean_w2",
        "hybrid_clean_w3",
    ]
    parser.add_argument("--retrievers", nargs="+", default=default_retrievers)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--rerank", help="cross-encoder name or directory")
    parser.add_argument("--rerank-label", default="rr", help="suffix of reranked variants")
    parser.add_argument("--rerank-max-length", type=int, default=512)
    parser.add_argument("--rerank-blend", choices=["none", "rrf"], default="none")
    parser.add_argument("--baseline", default="hybrid_clean", help="compare against this")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20, 50])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    docs = tenk_docs_with_questions(read_jsonl(args.questions), read_jsonl(args.documents))
    refs = build_doc_refs(docs, resolve_companies(docs, load_company_map(args.company_map)))
    excluded = set(load_exclusions(args.exclusions))
    covered = {
        row["id"]
        for row in json.loads(Path(args.coverage).read_text(encoding="utf-8"))
        if row["status"] == "covered"
    }

    questions = [
        EvalQuestion(
            id=q.id,
            question=q.question,
            ticker=refs[q.doc_name].ticker,
            fiscal_year=refs[q.doc_name].fiscal_year,
            evidence=tuple(e.text for e in q.evidence if e.text),
        )
        for q in load_questions(args.questions)
        if q.doc_name in refs
        and q.doc_name not in excluded
        and any(e.text for e in q.evidence)
        and (args.include_uncovered or q.id in covered)
    ]
    questions = split_questions(questions, args.split)
    print(f"{len(questions)} questions, setting={args.setting}, split={args.split}")

    dense = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )
    chunks = dense.get_chunks()
    sparse = Bm25Retriever(chunks)
    sparse_clean = Bm25Retriever(chunks, query_fn=clean_query)
    available: dict[str, Retriever] = {
        "dense": dense,
        "bm25": sparse,
        "bm25_clean": sparse_clean,
        "hybrid": HybridRetriever(dense, sparse),
        "hybrid_clean": HybridRetriever(dense, sparse_clean),
        "hybrid_clean_w2": HybridRetriever(dense, sparse_clean, weights=(2.0, 1.0)),
        "hybrid_clean_w3": HybridRetriever(dense, sparse_clean, weights=(3.0, 1.0)),
    }

    names = list(args.retrievers)
    if args.rerank:
        scorer = CrossEncoderScorer(args.rerank, max_length=args.rerank_max_length)
        for base in [n for n in args.retrievers if n in ("dense", "hybrid_clean")]:
            label = f"{base}+{args.rerank_label}"
            available[label] = RerankingRetriever(
                available[base],
                scorer,
                candidates=max(args.ks),
                blend=args.rerank_blend,
            )
            names.append(label)

    results = {}
    for name in names:
        results[name] = evaluate(
            questions,
            available[name],
            ks=args.ks,
            filter_to_filing=args.setting == "filing",
        )

    header = " ".join(f"R@{k:<3}" for k in args.ks)
    print(f"\n{'retriever':16} {header}   MRR")
    for name, res in results.items():
        recalls = " ".join(f"{res.recall[k]:.2f} " for k in args.ks)
        low, high = res.recall_ci.get(5, (0.0, 0.0))
        print(f"{name:16} {recalls}  {res.mrr:.3f}   (R@5 95% CI {low:.2f}-{high:.2f}, n={res.n})")

    if args.baseline in results:
        base = results[args.baseline]
        print(f"\npaired difference versus {args.baseline} (mean, 95% CI; CI excluding 0 = real)")
        for name, res in results.items():
            if name == args.baseline:
                continue
            r5 = paired_bootstrap(res.recall_values(5), base.recall_values(5))
            mrr = paired_bootstrap(res.rr_values(), base.rr_values())
            print(
                f"{name:22} R@5 {r5[0]:+.3f} ({r5[1]:+.3f}, {r5[2]:+.3f})   "
                f"MRR {mrr[0]:+.3f} ({mrr[1]:+.3f}, {mrr[2]:+.3f})"
            )

    suffix = f"_{args.rerank_label}" if args.rerank else ""
    out = Path(args.out or f"eval/results/retrieval_{args.setting}_{args.split}{suffix}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({n: r.to_dict() for n, r in results.items()}, indent=1), encoding="utf-8"
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
