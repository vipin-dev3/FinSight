"""Chroma-backed vector index with metadata filtering."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings

from finsight.ingestion.chunker import Chunk
from finsight.retrieval.types import SearchHit


class Embedder(Protocol):
    """Anything that can embed documents and queries (swappable, and fakeable in tests)."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for storage."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        ...


class SentenceTransformerEmbedder:
    """BGE embeddings via sentence-transformers (model is loaded lazily on first use)."""

    #: BGE models retrieve better when queries (not documents) carry this instruction.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages (normalised, so cosine similarity equals dot product)."""
        vectors = self._load().encode(
            list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return [[float(x) for x in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with the BGE instruction prefix."""
        return self.embed_documents([self.QUERY_PREFIX + text])[0]


class VectorIndex:
    """Persistent vector index of filing chunks."""

    def __init__(
        self, persist_dir: Path | str, embedder: Embedder, collection: str = "filings"
    ) -> None:
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
        self._embedder = embedder

    def count(self) -> int:
        """Number of chunks stored."""
        return int(self._collection.count())

    def upsert(self, chunks: Sequence[Chunk], batch_size: int = 64) -> int:
        """Embed and store chunks (idempotent: same ids overwrite). Returns chunks written."""
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                # chromadb types embeddings as invariant list[Sequence[float] | Sequence[int]]
                embeddings=self._embedder.embed_documents([c.text for c in batch]),  # type: ignore[arg-type]
                metadatas=[c.metadata() for c in batch],
            )
        return len(chunks)

    def get_chunks(
        self,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
        batch_size: int = 2000,
    ) -> list[SearchHit]:
        """Return every stored chunk matching the filters (score is 0.0), in batches."""
        where = _build_where(ticker=ticker, fiscal_year=fiscal_year, section=section)
        chunks: list[SearchHit] = []
        offset = 0
        while True:
            page = self._collection.get(
                where=where,
                include=["documents", "metadatas"],
                limit=batch_size,
                offset=offset,
            )
            ids = page.get("ids") or []
            documents = page.get("documents") or []
            metadatas = page.get("metadatas") or []
            chunks.extend(
                SearchHit(id=i, text=d, score=0.0, metadata=dict(m or {}))
                for i, d, m in zip(ids, documents, metadatas, strict=True)
            )
            if len(ids) < batch_size:
                return chunks
            offset += batch_size

    def delete_filing(self, accession: str) -> None:
        """Remove every chunk of one filing (used before re-ingesting it)."""
        self._collection.delete(where={"accession": accession})

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        """Return the top ``k`` chunks for a query, optionally filtered by metadata."""
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            # chromadb types query_embeddings as invariant list[Sequence[float] | Sequence[int]]
            query_embeddings=[self._embedder.embed_query(query)],  # type: ignore[arg-type]
            n_results=min(k, total),
            where=_build_where(ticker=ticker, fiscal_year=fiscal_year, section=section),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            SearchHit(id=i, text=d, score=1.0 - float(dist), metadata=dict(m or {}))
            for i, d, m, dist in zip(ids, documents, metadatas, distances, strict=True)
        ]


def _build_where(**filters: str | int | None) -> dict[str, Any] | None:
    """Translate keyword filters into a Chroma ``where`` clause (None when empty)."""
    clauses: list[dict[str, Any]] = [{k: v} for k, v in filters.items() if v is not None]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
