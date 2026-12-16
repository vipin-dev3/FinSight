"""Types shared by all retrievers."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel


class SearchHit(BaseModel):
    """One retrieval result."""

    id: str
    text: str
    score: float  # larger is better; the scale depends on the retriever
    metadata: dict[str, Any]


class Retriever(Protocol):
    """Anything that returns ranked chunks for a query, optionally filtered by metadata."""

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        """Return the top ``k`` hits, best first."""
        ...
