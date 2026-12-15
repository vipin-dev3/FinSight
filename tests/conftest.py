"""Shared fakes: an offline SEC server (httpx.MockTransport) and a deterministic embedder."""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

SAMPLE_HTML = (Path(__file__).parent / "fixtures" / "sample_10k.html").read_text(encoding="utf-8")

TICKERS = {
    "0": {"cik_str": 1234567, "ticker": "ACME", "title": "Acme Corp"},
    "1": {"cik_str": 7654321, "ticker": "OTHR", "title": "Other Inc"},
}

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-Q", "10-K", "8-K", "10-K", "10-K", "10-K"],
            "accessionNumber": [
                "0001234567-25-000010",
                "0001234567-25-000005",
                "0001234567-25-000004",
                "0001234567-24-000005",
                "0001234567-23-000005",
                "0001234567-22-000005",
            ],
            "filingDate": [
                "2025-05-01",
                "2025-02-20",
                "2025-02-01",
                "2024-02-20",
                "2023-02-20",
                "2022-02-20",
            ],
            "reportDate": [
                "2025-03-31",
                "2024-12-31",
                "2025-01-30",
                "2023-12-31",
                "2022-12-31",
                "2021-12-31",
            ],
            "primaryDocument": [
                "q.htm",
                "acme-10k-2024.htm",
                "8k.htm",
                "acme-10k-2023.htm",
                "acme-10k-2022.htm",
                "acme-10k-2021.htm",
            ],
        }
    }
}


class FakeSec:
    """Serves SEC-shaped responses offline and records every request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.fail_first = 0  # make the first N requests return 503
        self.archive_html = SAMPLE_HTML  # what /Archives/ URLs return

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if len(self.requests) <= self.fail_first:
            return httpx.Response(503)
        url = str(request.url)
        if url == "https://www.sec.gov/files/company_tickers.json":
            return httpx.Response(200, json=TICKERS)
        if url == "https://data.sec.gov/submissions/CIK0001234567.json":
            return httpx.Response(200, json=SUBMISSIONS)
        if url.startswith("https://www.sec.gov/Archives/edgar/data/1234567/"):
            return httpx.Response(200, text=self.archive_html)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def archive_requests(self) -> list[str]:
        return [str(r.url) for r in self.requests if "/Archives/" in str(r.url)]


class HashEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors."""

    dim = 256

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture
def sec() -> FakeSec:
    return FakeSec()


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()
