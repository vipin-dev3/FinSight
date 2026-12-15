"""Minimal SEC EDGAR client: ticker -> CIK, list 10-K filings, download with a disk cache."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

logger = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class EdgarError(RuntimeError):
    """Raised for EDGAR lookup problems (unknown ticker, missing User-Agent, ...)."""


@dataclass(frozen=True)
class Filing:
    """One 10-K filing."""

    ticker: str
    cik: int
    accession: str  # e.g. "0000320193-24-000123"
    form: str
    filing_date: str  # YYYY-MM-DD
    period_end: str  # YYYY-MM-DD, may be empty
    primary_document: str

    @property
    def fiscal_year(self) -> int:
        """Calendar year of the period end (falls back to the filing year).

        Note: companies whose fiscal year ends in January label years differently
        (e.g. FY2024 ending Jan 2025). We keep ``period_end`` so this can be refined.
        """
        return int((self.period_end or self.filing_date)[:4])

    @property
    def url(self) -> str:
        """Public URL of the primary filing document."""
        return ARCHIVE_URL.format(
            cik=self.cik,
            acc_nodash=self.accession.replace("-", ""),
            doc=self.primary_document,
        )


def _is_retryable(exc: BaseException) -> bool:
    """Retry network errors and throttling/server errors, never client errors like 404."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS
    return False


class EdgarClient:
    """Polite SEC EDGAR client: descriptive User-Agent, rate limit, retries, disk cache."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path | str,
        *,
        http: httpx.Client | None = None,
        min_interval_s: float = 0.15,
        max_retries: int = 3,
        wait_initial_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create a client.

        Args:
            user_agent: Descriptive agent string required by the SEC, e.g.
                ``"Jane Doe jane@example.com"``.
            cache_dir: Directory where downloaded filings are stored.
            http: Injectable HTTP client (tests pass one with ``httpx.MockTransport``).
            min_interval_s: Minimum delay between requests (SEC allows 10 per second).
            max_retries: Attempts per request for transient failures.
            wait_initial_s: Initial retry backoff; use 0 in tests.
            sleep_fn: Injectable sleep, for tests.
            clock_fn: Injectable monotonic clock, for tests.
        """
        if not user_agent.strip():
            raise EdgarError(
                "SEC requires a descriptive User-Agent such as 'Your Name you@example.com'. "
                "Set SEC_USER_AGENT in your .env file."
            )
        self._headers = {"User-Agent": user_agent.strip()}
        self._cache_dir = Path(cache_dir)
        self._http = http or httpx.Client(timeout=30.0, follow_redirects=True)
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._wait_initial_s = wait_initial_s
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request = float("-inf")
        self._cik_by_ticker: dict[str, int] | None = None

    # ------------------------------------------------------------------ HTTP

    def _throttle(self) -> None:
        wait = self._min_interval_s - (self._clock() - self._last_request)
        if wait > 0:
            self._sleep(wait)
        self._last_request = self._clock()

    def _get_once(self, url: str) -> httpx.Response:
        self._throttle()
        response = self._http.get(url, headers=self._headers)
        response.raise_for_status()
        return response

    def _get(self, url: str) -> httpx.Response:
        retrying = Retrying(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(
                multiplier=self._wait_initial_s,
                max=10.0,
                jitter=min(1.0, self._wait_initial_s),
            ),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        return retrying(self._get_once, url)

    # ------------------------------------------------------------- public API

    def cik_for_ticker(self, ticker: str) -> int:
        """Return the CIK for a ticker (case-insensitive)."""
        if self._cik_by_ticker is None:
            data: dict[str, dict[str, Any]] = self._get(TICKERS_URL).json()
            self._cik_by_ticker = {
                row["ticker"].upper(): int(row["cik_str"]) for row in data.values()
            }
        try:
            return self._cik_by_ticker[ticker.upper()]
        except KeyError:
            raise EdgarError(f"Unknown ticker: {ticker!r}") from None

    def list_10k_filings(self, ticker: str, limit: int = 3) -> list[Filing]:
        """Return the ``limit`` most recent 10-K filings, newest first."""
        cik = self.cik_for_ticker(ticker)
        data = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        recent = data["filings"]["recent"]
        filings: list[Filing] = []
        for form, accession, filed, period, document in zip(
            recent["form"],
            recent["accessionNumber"],
            recent["filingDate"],
            recent["reportDate"],
            recent["primaryDocument"],
            strict=True,
        ):
            if form != "10-K":
                continue
            filings.append(
                Filing(
                    ticker=ticker.upper(),
                    cik=cik,
                    accession=accession,
                    form=form,
                    filing_date=filed,
                    period_end=period,
                    primary_document=document,
                )
            )
        filings.sort(key=lambda f: f.filing_date, reverse=True)
        return filings[:limit]

    def download(self, filing: Filing) -> Path:
        """Download a filing's HTML (or return the cached copy) and return its path."""
        path = self._cache_dir / filing.ticker / f"{filing.accession}.html"
        if path.exists():
            logger.info("Cache hit: %s", path)
            return path
        response = self._get(filing.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        logger.info("Downloaded %s (%d bytes)", filing.url, len(response.content))
        return path
