"""Training a cross-encoder reranker: pair files, batching, metrics and the training loop."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Pair:
    """One (query, passage) training example."""

    group: str  # all pairs of one question share a group
    query: str
    passage: str
    label: int  # 1 = answers the question, 0 = does not


def read_pairs(path: Path | str) -> list[Pair]:
    """Read a JSONL file of ``{group, query, passage, label}`` records."""
    with open(path, encoding="utf-8") as handle:
        return [Pair(**json.loads(line)) for line in handle if line.strip()]


def iter_batches(
    pairs: Sequence[Pair], batch_size: int, rng: random.Random
) -> Iterator[list[Pair]]:
    """Shuffle once and yield consecutive batches covering every pair exactly once."""
    order = list(pairs)
    rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield order[start : start + batch_size]


def group_top1(pairs: Sequence[Pair], scores: Sequence[float]) -> float:
    """Share of questions whose positive passage outscores all of its negatives."""
    best: dict[str, tuple[float, int]] = {}
    for pair, score in zip(pairs, scores, strict=True):
        if pair.group not in best or score > best[pair.group][0]:
            best[pair.group] = (score, pair.label)
    groups_with_positive = {p.group for p in pairs if p.label == 1}
    if not groups_with_positive:
        return 0.0
    return sum(1 for g in groups_with_positive if best[g][1] == 1) / len(groups_with_positive)


def label_balance(pairs: Sequence[Pair]) -> dict[str, Any]:
    """Counts used in logs: pairs, questions, positives and negatives."""
    groups: dict[str, int] = defaultdict(int)
    for pair in pairs:
        groups[pair.group] += 1
    positives = sum(p.label for p in pairs)
    return {
        "pairs": len(pairs),
        "questions": len(groups),
        "positives": positives,
        "negatives": len(pairs) - positives,
    }


def train(
    train_pairs: Sequence[Pair],
    valid_pairs: Sequence[Pair],
    *,
    base_model: str,
    output_dir: str,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    seed: int = 0,
) -> list[dict[str, float]]:
    """Fine-tune a one-output cross-encoder with binary cross-entropy and save it.

    Returns one log record per epoch (training loss, validation loss and top-1 accuracy).
    The model and tokenizer are saved to ``output_dir`` and can be loaded by CrossEncoderScorer.
    """
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=1)
    model.to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    steps = epochs * ((len(train_pairs) + batch_size - 1) // batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)  # type: ignore[no-untyped-call]

    def forward(batch: Sequence[Pair]) -> Any:
        encoded = tokenizer(
            [p.query for p in batch],
            [p.passage for p in batch],
            truncation="only_second",
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        return model(**encoded).logits.reshape(len(batch))

    def evaluate() -> tuple[float, float]:
        model.eval()
        scores: list[float] = []
        total_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(valid_pairs), batch_size):
                batch = valid_pairs[start : start + batch_size]
                logits = forward(batch)
                labels = torch.tensor([float(p.label) for p in batch], device=device)
                total_loss += loss_fn(logits, labels).item() * len(batch)
                scores.extend(logits.float().cpu().tolist())
        model.train()
        n = max(1, len(valid_pairs))
        return total_loss / n, group_top1(valid_pairs, scores)

    log: list[dict[str, float]] = []
    rng = random.Random(seed)
    model.train()
    for epoch in range(1, epochs + 1):
        running, seen = 0.0, 0
        for step, batch in enumerate(iter_batches(train_pairs, batch_size, rng), start=1):
            logits = forward(batch)
            labels = torch.tensor([float(p.label) for p in batch], device=device)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item() * len(batch)
            seen += len(batch)
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}: train loss {running / seen:.4f}", flush=True)
        valid_loss, valid_top1 = evaluate() if valid_pairs else (0.0, 0.0)
        record = {
            "epoch": float(epoch),
            "train_loss": running / max(1, seen),
            "valid_loss": valid_loss,
            "valid_top1": valid_top1,
        }
        log.append(record)
        print(f"epoch {epoch}: {record}", flush=True)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    Path(output_dir, "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log
