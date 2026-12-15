"""Tests for FinanceBench helpers (no network, no dataset files needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finsight.benchmark.financebench import (
    CompanyRef,
    MissingCompanyError,
    load_company_map,
    normalize_doc_type,
    read_jsonl,
    resolve_companies,
    tenk_docs_with_questions,
)

QUESTIONS = [
    {"doc_name": "ACME_2019_10K", "question": "q1"},
    {"doc_name": "ACME_2019_10K", "question": "q2"},
    {"doc_name": "ACME_2020_10Q", "question": "q3"},
    {"doc_name": "BETA_2018_10K", "question": "q4"},
    {"doc_name": "GHOST_2020_10K", "question": "q5"},  # not in the document list
]
DOCUMENTS = [
    {"doc_name": "ACME_2019_10K", "company": "Acme", "doc_type": "10k", "doc_period": 2019},
    {"doc_name": "ACME_2020_10Q", "company": "Acme", "doc_type": "10q", "doc_period": 2020},
    {"doc_name": "BETA_2018_10K", "company": "Beta", "doc_type": "10-K", "doc_period": "2018"},
    {"doc_name": "ACME_2015_10K", "company": "Acme", "doc_type": "10k", "doc_period": 2015},
]


def test_normalize_doc_type() -> None:
    assert {normalize_doc_type(v) for v in ("10k", "10-K", "10K")} == {"10k"}
    assert normalize_doc_type("10q") != "10k"


def test_only_10k_docs_with_questions_are_selected() -> None:
    docs = tenk_docs_with_questions(QUESTIONS, DOCUMENTS)
    assert [(d.doc_name, d.fiscal_year, d.n_questions) for d in docs] == [
        ("ACME_2019_10K", 2019, 2),
        ("BETA_2018_10K", 2018, 1),
    ]


def test_company_map_roundtrip_and_resolution(tmp_path: Path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"Acme": {"ticker": "ACME"}, "Beta": {"ticker": "BETA", "cik": 5}}))
    company_map = load_company_map(path)
    assert company_map["Beta"] == CompanyRef(ticker="BETA", cik=5)
    docs = tenk_docs_with_questions(QUESTIONS, DOCUMENTS)
    assert set(resolve_companies(docs, company_map)) == {"Acme", "Beta"}


def test_missing_companies_are_reported_together() -> None:
    docs = tenk_docs_with_questions(QUESTIONS, DOCUMENTS)
    with pytest.raises(MissingCompanyError) as exc_info:
        resolve_companies(docs, {})
    assert "Acme" in str(exc_info.value) and "Beta" in str(exc_info.value)


def test_read_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]
