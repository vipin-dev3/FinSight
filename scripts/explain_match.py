"""Show why a question's evidence is (not) found in the index.

Usage:
    python scripts/explain_match.py financebench_id_02608
Prints the evidence, the best matching chunk, and the parts of the evidence that appear nowhere
in the filing (comparing letters and digits only, so spacing differences do not matter).
"""

from __future__ import annotations

import argparse

from finsight.benchmark.financebench import (
    build_doc_refs,
    load_company_map,
    load_questions,
    read_jsonl,
    resolve_companies,
    tenk_docs_with_questions,
)
from finsight.config import get_settings
from finsight.eval.matching import Fingerprint, overlap
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.textutil import squash

WINDOW = 40


def main() -> None:
    """Explain one question."""
    settings = get_settings()
    bench = settings.data_dir / "financebench"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question_id")
    parser.add_argument("--collection", default="financebench")
    args = parser.parse_args()

    questions = load_questions(bench / "financebench_open_source.jsonl")
    docs = tenk_docs_with_questions(
        read_jsonl(bench / "financebench_open_source.jsonl"),
        read_jsonl(bench / "financebench_document_information.jsonl"),
    )
    refs = build_doc_refs(
        docs, resolve_companies(docs, load_company_map("eval/financebench_company_map.json"))
    )
    question = next(q for q in questions if q.id == args.question_id)
    ref = refs[question.doc_name]
    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )
    chunks = index.get_chunks(ticker=ref.ticker, fiscal_year=ref.fiscal_year)
    filing_text = "|".join(squash(c.text) for c in chunks)
    print(f"{question.id}  {question.doc_name}  ({len(chunks)} chunks)\nQ: {question.question}\n")

    for number, ev in enumerate(question.evidence, start=1):
        fp = Fingerprint.from_text(ev.text)
        scored = [(overlap(fp, Fingerprint.from_text(c.text)), c) for c in chunks]
        best_value, best_chunk = max(
            scored, key=lambda pair: max(pair[0].fraction, pair[0].char_fraction)
        )
        print(f"--- evidence {number} (page {ev.page}), {len(ev.text)} characters")
        print(ev.text[:700].replace("\n", " "))
        print(
            f"\nbest chunk: item {best_chunk.metadata.get('section')}  word overlap "
            f"{best_value.fraction:.2f}  character overlap {best_value.char_fraction:.2f}  "
            f"numbers {best_value.numeric_fraction:.2f}"
        )
        print(best_chunk.text[:700].replace("\n", " "))
        squashed = squash(ev.text)
        windows = [squashed[i : i + WINDOW] for i in range(0, len(squashed) - WINDOW + 1, WINDOW)]
        missing = [w for w in windows if w not in filing_text]
        print(
            f"\n{len(missing)} of {len(windows)} 40-character windows of the evidence "
            "are NOT in the filing"
        )
        for window in missing[:8]:
            print("   missing:", window)


if __name__ == "__main__":
    main()
