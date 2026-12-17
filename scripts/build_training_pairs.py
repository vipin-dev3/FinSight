"""Turn generated questions into training pairs with hard negatives.

For every question: the source chunk is the positive; negatives are high-ranking chunks of the SAME
filing (found with the hybrid_clean retriever) that do not answer it. Pairs are split into train and
validation by filing, so no filing appears in both.

Usage:
    python scripts/build_training_pairs.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from finsight.config import get_settings
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex
from finsight.rerank.data import is_validation, mine_negatives
from finsight.rerank.training import Pair, label_balance
from finsight.retrieval.query import clean_query
from finsight.retrieval.retrievers import Bm25Retriever, HybridRetriever


def main() -> None:
    """Mine negatives and write train.jsonl and valid.jsonl."""
    settings = get_settings()
    train_dir = settings.data_dir / "training"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="filings", help="the DEMO collection")
    parser.add_argument("--questions", default=str(train_dir / "questions.jsonl"))
    parser.add_argument("--out-dir", default=str(train_dir))
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection=args.collection,
    )
    chunks = index.get_chunks()
    by_id = {c.id: c for c in chunks}
    retriever = HybridRetriever(index, Bm25Retriever(chunks, query_fn=clean_query))
    rng = random.Random(args.seed)

    train: list[Pair] = []
    valid: list[Pair] = []
    skipped: Counter[str] = Counter()
    lines = Path(args.questions).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    for number, row in enumerate(rows):
        positive = by_id.get(row["chunk_id"])
        if positive is None:
            skipped["positive chunk missing"] += 1
            continue
        candidates = retriever.search(
            row["question"],
            args.candidates,
            ticker=row["ticker"],
            fiscal_year=row["fiscal_year"],
        )
        negatives = mine_negatives(candidates, positive, rng=rng, k=args.negatives)
        if not negatives:
            skipped["no negatives"] += 1
            continue
        group = f"{row['chunk_id']}#{number}"
        pairs = [Pair(group, row["question"], positive.text, 1)]
        pairs += [Pair(group, row["question"], n.text, 0) for n in negatives]
        (valid if is_validation(row["accession"]) else train).extend(pairs)
        if number % 200 == 0:
            print(f"{number}/{len(rows)} questions processed", flush=True)

    out_dir = Path(args.out_dir)
    for name, pairs in (("train", train), ("valid", valid)):
        path = out_dir / f"{name}.jsonl"
        records = [
            {"group": p.group, "query": p.query, "passage": p.passage, "label": p.label}
            for p in pairs
        ]
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        print(name, label_balance(pairs), "->", path)
    print("skipped:", dict(skipped))


if __name__ == "__main__":
    main()
