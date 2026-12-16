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


class Evidence(BaseModel):
    """One gold evidence passage of a question."""

    doc_name: str
    text: str
    page: int | None = None


class BenchQuestion(BaseModel):
    """A FinanceBench question with its gold evidence."""

    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    evidence: list[Evidence]


class DocRef(BaseModel):
    """Which filing in the index a benchmark document corresponds to."""

    ticker: str
    fiscal_year: int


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


def load_questions(path: Path | str) -> list[BenchQuestion]:
    """Load the open-source question file into typed objects."""
    questions: list[BenchQuestion] = []
    for row in read_jsonl(path):
        evidence = [
            Evidence(
                doc_name=str(item.get("doc_name") or row[Q_DOC]),
                text=str(item.get("evidence_text") or ""),
                page=item.get("evidence_page_num"),
            )
            for item in (row.get("evidence") or [])
        ]
        questions.append(
            BenchQuestion(
                id=str(row["financebench_id"]),
                company=str(row.get("company", "")),
                doc_name=str(row[Q_DOC]),
                question=str(row["question"]),
                answer=str(row.get("answer", "")),
                question_type=str(row.get("question_type", "")),
                evidence=evidence,
            )
        )
    return questions


def build_doc_refs(
    docs: Iterable[BenchDoc], company_map: dict[str, CompanyRef]
) -> dict[str, DocRef]:
    """``{doc_name: DocRef}``: the ticker and fiscal year under which each document is indexed."""
    return {
        d.doc_name: DocRef(ticker=company_map[d.company].ticker, fiscal_year=d.fiscal_year)
        for d in docs
    }


def load_exclusions(path: Path | str) -> dict[str, str]:
    """Load ``{doc_name: reason}`` for documents left out of the evaluation (no file = none)."""
    target = Path(path)
    if not target.exists():
        return {}
    return {str(k): str(v) for k, v in json.loads(target.read_text(encoding="utf-8")).items()}
