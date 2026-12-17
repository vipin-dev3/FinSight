"""How long are our chunks in the reranker's tokens? Do they get truncated?

Usage:
    python scripts/token_stats.py [model-name]
"""

from __future__ import annotations

import random
import sys

from transformers import AutoTokenizer

from finsight.config import get_settings
from finsight.eval.matching import Fingerprint
from finsight.ingestion.indexer import SentenceTransformerEmbedder, VectorIndex


def percentile(values: list[int], share: float) -> int:
    """Simple percentile of a sorted copy."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def main() -> None:
    """Sample benchmark chunks and report token lengths for table-like and text chunks."""
    settings = get_settings()
    model = sys.argv[1] if len(sys.argv) > 1 else "cross-encoder/ms-marco-MiniLM-L-6-v2"
    tokenizer = AutoTokenizer.from_pretrained(model)
    index = VectorIndex(
        settings.data_dir / "chroma",
        SentenceTransformerEmbedder(settings.embedding_model),
        collection="financebench",
    )
    chunks = index.get_chunks()
    random.Random(0).shuffle(chunks)
    groups: dict[str, list[int]] = {"table-like": [], "text": []}
    for chunk in chunks[:600]:
        numbers = len(Fingerprint.from_text(chunk.text).numbers)
        kind = "table-like" if numbers >= 25 else "text"
        groups[kind].append(len(tokenizer(chunk.text)["input_ids"]))
    for kind, lengths in groups.items():
        if not lengths:
            continue
        over384 = sum(n > 384 for n in lengths) / len(lengths)
        over512 = sum(n > 512 for n in lengths) / len(lengths)
        print(
            f"{kind:11} n={len(lengths):3d}  median {percentile(lengths, 0.5)}  "
            f"p90 {percentile(lengths, 0.9)}  >384: {over384:.0%}  >512: {over512:.0%}"
        )


if __name__ == "__main__":
    main()
