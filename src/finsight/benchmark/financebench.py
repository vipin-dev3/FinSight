"""Read FinanceBench files and work out which 10-K filings its questions need."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

# Field names in the FinanceBench jsonl files. If the dataset changes, edit them here.
Q_DOC = "doc_name"
D_DOC = "doc_name"
D_COMPANY = "company"
D_TYPE = "doc_type"
D_PERIOD = "doc_period"


class BenchDoc(BaseModel):
    """A 10-K filing that at least one FinanceBench question is about."""

    company: str
    doc_name: str
    fiscal_year: int
    n_questions: int


class CompanyRef(BaseModel):
    """How to find a FinanceBench company on EDGAR."""

    ticker: str
    cik: int | None = None  # set for delisted companies that are missing from the ticker table


class MissingCompanyError(KeyError):
    """Raised when companies in the benchmark are absent from the company map."""


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a jsonl file into a list of dicts."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_doc_type(value: str) -> str:
    """Lower-case and strip punctuation: ``"10-K"`` and ``"10k"`` both become ``"10k"``."""
    return re.sub(r"[^a-z0-9]", "", value.lower())


def tenk_docs_with_questions(
    questions: Iterable[dict[str, Any]], documents: Iterable[dict[str, Any]]
) -> list[BenchDoc]:
    """10-K documents referenced by at least one question, sorted by company and year."""
    counts = Counter(q[Q_DOC] for q in questions)
    by_name = {d[D_DOC]: d for d in documents}
    result: list[BenchDoc] = []
    for name, count in counts.items():
        doc = by_name.get(name)
        if doc is None or normalize_doc_type(str(doc[D_TYPE])) != "10k":
            continue
        result.append(
            BenchDoc(
                company=str(doc[D_COMPANY]),
                doc_name=name,
                fiscal_year=int(doc[D_PERIOD]),
                n_questions=count,
            )
        )
    return sorted(result, key=lambda d: (d.company, d.fiscal_year))


def load_company_map(path: Path | str) -> dict[str, CompanyRef]:
    """Load ``{company name: {"ticker": ..., "cik": ...}}`` from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: CompanyRef(**ref) for name, ref in raw.items()}


def resolve_companies(
    docs: Iterable[BenchDoc], company_map: dict[str, CompanyRef]
) -> dict[str, CompanyRef]:
    """Return the map entries needed by ``docs``; fail with ALL missing names at once."""
    needed = {d.company for d in docs}
    missing = sorted(needed - set(company_map))
    if missing:
        raise MissingCompanyError(f"Add these companies to the company map: {missing}")
    return {name: company_map[name] for name in needed}
