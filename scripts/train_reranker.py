"""Fine-tune the cross-encoder reranker on the generated pairs.

Usage:
    python scripts/train_reranker.py
Needs a GPU for a reasonable run time. On CPU lower --batch-size and --max-length, or train on
a free Colab or Kaggle GPU (upload data/training/train.jsonl and valid.jsonl, download the model).
"""

from __future__ import annotations

import argparse
import time

from finsight.config import get_settings
from finsight.rerank.training import label_balance, read_pairs, train


def main() -> None:
    """Train and save the model."""
    settings = get_settings()
    train_dir = settings.data_dir / "training"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(train_dir / "train.jsonl"))
    parser.add_argument("--valid", default=str(train_dir / "valid.jsonl"))
    parser.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--out", default="models/reranker-ft")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_pairs, valid_pairs = read_pairs(args.train), read_pairs(args.valid)
    print("train", label_balance(train_pairs))
    print("valid", label_balance(valid_pairs))
    start = time.perf_counter()
    log = train(
        train_pairs,
        valid_pairs,
        base_model=args.base,
        output_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(f"finished in {(time.perf_counter() - start) / 60:.1f} min; saved to {args.out}")
    print(log)


if __name__ == "__main__":
    main()
