"""Generate reranker training questions from the DEMO corpus with a free LLM.

Resumable: chunks that already have questions in the output file are skipped, so you can run it
in several sessions (free tiers have daily limits). Use --limit for a small review batch first.

Usage:
    python scripts/generate_training_questions.py --limit 40      # review batch
    python scripts/generate_training_questions.py                 # continue to the full target
Tip: a small fast model is enough and has the largest free quota, for example
    GROQ_MODEL=groq/llama-3.1-8b-instant in .env (limits change; check your provider's page).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from finsight.benchmark.financebench import load_questions
from finsight.config import get_settings
from finsight.eval.matching import Fingerprint
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.llm import AllProvidersFailedError, get_llm_client
from finsight.rerank.data import (
    COMPANY_NAMES,
    build_prompt,
    filter_questions,
    is_contaminated,
    parse_questions,
    sample_chunks,
)


def main() -> None:
    """Choose chunks (decontaminated against benchmark evidence), then ask the LLM."""
    settings = get_settings()
    bench = settings.data_dir / "financebench"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="filings", help="the DEMO collection")
    parser.add_argument("--n", type=int, default=900, help="target number of chunks")
    parser.add_argument("--limit", type=int, default=None, help="max NEW chunks this run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.5, help="seconds between calls")
    parser.add_argument("--max-failures", type=int, default=8, help="stop after this many in a row")
    parser.add_argument("--out", default=str(settings.data_dir / "training" / "questions.jsonl"))
    parser.add_argument("--questions", default=str(bench / "financebench_open_source.jsonl"))
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )
    gold = [
        Fingerprint.from_text(e.text)
        for q in load_questions(args.questions)
        for e in q.evidence
        if e.text
    ]

    candidates = sample_chunks(index.get_chunks(), int(args.n * 1.4), seed=args.seed)
    chosen, dropped = [], 0
    for chunk in candidates:
        if len(chosen) >= args.n:
            break
        if is_contaminated(Fingerprint.from_text(chunk.text), gold):
            dropped += 1
            continue
        chosen.append(chunk)
    print(f"{len(chosen)} chunks chosen; {dropped} dropped as overlapping benchmark evidence")
    manifest = {"chunk_ids": [c.id for c in chosen], "dropped_contaminated": dropped}
    (out.parent / "chunks.json").write_text(json.dumps(manifest), encoding="utf-8")

    done: set[str] = set()
    if out.exists():
        lines = out.read_text(encoding="utf-8").splitlines()
        done = {json.loads(line)["chunk_id"] for line in lines if line}
    todo = [c for c in chosen if c.id not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(done)} chunks already done; processing {len(todo)}")

    client = get_llm_client()
    providers: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    failures, written = 0, 0
    with out.open("a", encoding="utf-8") as handle:
        for number, chunk in enumerate(todo, start=1):
            meta = chunk.metadata
            name = COMPANY_NAMES.get(str(meta["ticker"]), str(meta["ticker"]))
            messages = build_prompt(
                name, int(meta["fiscal_year"]), str(meta["section_title"]), chunk.text
            )
            try:
                result = client.complete(messages, temperature=0.7, max_tokens=600)
            except AllProvidersFailedError as error:
                failures += 1
                print(f"all providers failed ({failures} in a row): {str(error)[:200]}")
                if failures >= args.max_failures:
                    print("too many failures in a row: stopping; run again later to resume")
                    break
                time.sleep(30)
                continue
            failures = 0
            providers[result.provider] += 1
            for item in filter_questions(parse_questions(result.text), chunk.text):
                kinds[item["type"]] += 1
                written += 1
                record = {
                    "chunk_id": chunk.id,
                    "accession": meta["accession"],
                    "ticker": meta["ticker"],
                    "fiscal_year": meta["fiscal_year"],
                    "section": meta["section"],
                    "type": item["type"],
                    "question": item["question"],
                    "provider": result.provider,
                }
                handle.write(json.dumps(record) + "\n")
            handle.flush()
            if number % 25 == 0:
                print(f"{number}/{len(todo)} chunks, {written} questions, {dict(providers)}")
            time.sleep(args.sleep)
    print(f"done: {written} questions written; types {dict(kinds)}; providers {dict(providers)}")


if __name__ == "__main__":
    main()
