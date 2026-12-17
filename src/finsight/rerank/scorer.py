"""Scoring (query, passage) pairs with a cross-encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class Scorer(Protocol):
    """Anything that scores how well passages answer a query (larger is better)."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance score per passage, in the same order."""
        ...


class CrossEncoderScorer:
    """A Hugging Face sequence-classification model with one output (a relevance logit).

    The default is a small open MS MARCO cross-encoder (22M parameters) that runs on a laptop CPU.
    A fine-tuned model saved with ``save_pretrained`` can be loaded by passing its directory.
    The model is loaded lazily, on the first call to :meth:`score`.
    """

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        max_length: int = 384,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        self._name = model
        self._max_length = max_length
        self._batch_size = batch_size
        self._device_name = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._device = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self._name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self._name)
        self._device = self._device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)
        self._model.eval()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance logits for ``passages``; the passage is truncated, never the query."""
        if not passages:
            return []
        import torch

        self._load()
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(passages), self._batch_size):
                batch = list(passages[start : start + self._batch_size])
                encoded = self._tokenizer(
                    [query] * len(batch),
                    batch,
                    truncation="only_second",
                    max_length=self._max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self._device)
                logits = self._model(**encoded).logits
                scores.extend(logits.reshape(len(batch), -1)[:, 0].float().cpu().tolist())
        return scores
