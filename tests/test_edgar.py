"""Tests for the EDGAR client, fully offline via httpx.MockTransport."""

from __future__ import annotations

from pathlib import Path

import pytest

from finsight.ingestion.edgar import EdgarClient, EdgarError

from .conftest import SAMPLE_HTML, FakeSec

UA = "Test User test@example.com"


def make_client(tmp_path: Path, sec: FakeSec) -> EdgarClient:
    return EdgarClient(UA, tmp_path / "raw", http=sec.client(), min_interval_s=0, wait_initial_s=0)


def test_requires_user_agent(tmp_path: Path) -> None:
    with pytest.raises(EdgarError):
        EdgarClient("   ", tmp_path)


def test_cik_lookup_is_case_insensitive(tmp_path: Path, sec: FakeSec) -> None:
    client = make_client(tmp_path, sec)
    assert client.cik_for_ticker("acme") == 1234567
    assert client.cik_for_ticker("ACME") == 1234567
    assert len(sec.requests) == 1  # ticker table fetched once and cached


def test_unknown_ticker(tmp_path: Path, sec: FakeSec) -> None:
    with pytest.raises(EdgarError):
        make_client(tmp_path, sec).cik_for_ticker("NOPE")


def test_lists_only_10k_newest_first_with_limit(tmp_path: Path, sec: FakeSec) -> None:
    filings = make_client(tmp_path, sec).list_10k_filings("acme", limit=2)
    assert [f.accession for f in filings] == ["0001234567-25-000005", "0001234567-24-000005"]
    assert all(f.form == "10-K" for f in filings)
    assert [f.fiscal_year for f in filings] == [2024, 2023]
    assert filings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456725000005/acme-10k-2024.htm"
    )


def test_download_is_cached(tmp_path: Path, sec: FakeSec) -> None:
    client = make_client(tmp_path, sec)
    filing = client.list_10k_filings("ACME", limit=1)[0]
    first = client.download(filing)
    second = client.download(filing)
    assert first == second
    assert first.read_text(encoding="utf-8") == SAMPLE_HTML
    assert len(sec.archive_requests()) == 1


def test_sends_user_agent_on_every_request(tmp_path: Path, sec: FakeSec) -> None:
    client = make_client(tmp_path, sec)
    client.list_10k_filings("ACME", limit=1)
    assert sec.requests
    assert all(r.headers["user-agent"] == UA for r in sec.requests)


def test_retries_transient_503(tmp_path: Path, sec: FakeSec) -> None:
    sec.fail_first = 2
    assert make_client(tmp_path, sec).cik_for_ticker("ACME") == 1234567
    assert len(sec.requests) == 3


def test_does_not_retry_404(tmp_path: Path, sec: FakeSec) -> None:
    import httpx

    client = make_client(tmp_path, sec)
    filing = client.list_10k_filings("ACME", limit=1)[0]
    sec.requests.clear()
    bad = type(filing)(**{**filing.__dict__, "primary_document": "x.htm", "cik": 999})
    with pytest.raises(httpx.HTTPStatusError):
        client.download(bad)
    assert len(sec.requests) == 1
