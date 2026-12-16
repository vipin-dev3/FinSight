"""Split section text into retrieval-sized chunks (paragraph-aligned, word-counted)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from finsight.ingestion.parser import ITEM_TITLES

if TYPE_CHECKING:
    from finsight.ingestion.edgar import Filing


class Chunk(BaseModel):
    """A retrievable piece of a filing, with the metadata needed for citations."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    ticker: str
    fiscal_year: int
    section: str
    section_title: str
    accession: str
    source_url: str
    chunk_index: int

    def metadata(self) -> dict[str, str | int]:
        """Metadata stored next to the vector (everything except id and text)."""
        return self.model_dump(exclude={"id", "text"})


def chunk_text(text: str, *, max_words: int = 220, overlap_words: int = 40) -> list[str]:
    """Pack paragraphs into chunks of at most ``max_words`` words.

    Design choices (be ready to explain them in an interview):
    * Paragraph-aligned: a chunk never cuts a paragraph or a table row in half unless the
      paragraph alone exceeds ``max_words``.
    * Overlap is applied only when a single paragraph has to be split, so neighbouring
      chunks of long paragraphs share context while normal chunks stay clean.
    * Sizes are counted in words, not tokens, to avoid a tokenizer dependency.
    """
    if max_words <= overlap_words:
        raise ValueError("max_words must be larger than overlap_words")

    chunks: list[str] = []
    current: list[str] = []
    count = 0

    def flush() -> None:
        nonlocal current, count
        if current:
            chunks.append("\n".join(current))
        current, count = [], 0

    for paragraph in (p.strip() for p in text.split("\n")):
        if not paragraph:
            continue
        words = paragraph.split()
        if len(words) > max_words:
            flush()
            chunks.extend(_split_long(words, max_words, overlap_words))
            continue
        if count + len(words) > max_words:
            flush()
        current.append(paragraph)
        count += len(words)
    flush()
    return chunks


def _split_long(words: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Split one very long paragraph into overlapping windows."""
    step = max_words - overlap_words
    pieces: list[str] = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return pieces


def build_chunks(
    filing: Filing,
    sections: dict[str, str],
    *,
    max_words: int = 220,
    overlap_words: int = 40,
    min_words: int = 10,
) -> list[Chunk]:
    """Chunk every section of one filing and attach citation metadata.

    Chunk ids are deterministic (``accession:item:index``), so re-ingesting a filing
    overwrites its chunks instead of duplicating them. Chunks shorter than ``min_words``
    (stray headings, page numbers) are dropped.
    """
    return build_section_chunks(
        sections,
        ticker=filing.ticker,
        fiscal_year=filing.fiscal_year,
        accession=filing.accession,
        source_url=filing.url,
        max_words=max_words,
        overlap_words=overlap_words,
        min_words=min_words,
    )


def build_section_chunks(
    sections: dict[str, str],
    *,
    ticker: str,
    fiscal_year: int,
    accession: str,
    source_url: str,
    max_words: int = 220,
    overlap_words: int = 40,
    min_words: int = 10,
) -> list[Chunk]:
    """Like :func:`build_chunks`, from plain metadata (used when only chunks are stored)."""
    chunks: list[Chunk] = []
    for item, body in sections.items():
        pieces = [
            p
            for p in chunk_text(body, max_words=max_words, overlap_words=overlap_words)
            if len(p.split()) >= min_words
        ]
        title = ITEM_TITLES.get(item, "Full filing" if item == "FULL" else f"Item {item}")
        for index, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{accession}:{item}:{index}",
                    text=piece,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    section=item,
                    section_title=title,
                    accession=accession,
                    source_url=source_url,
                    chunk_index=index,
                )
            )
    return chunks
