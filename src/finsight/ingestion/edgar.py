"""Minimal SEC EDGAR client: ticker -> CIK, list 10-K filings, download with a disk cache."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection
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
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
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
        """Fiscal year of the filing.

        Normally the calendar year of the period end. 52/53-week filers (for example
        Johnson & Johnson) can end a year in the first days of January; that period
        belongs to the previous year (period end 2023-01-01 is fiscal 2022). Retailers
        ending in late January keep the period-end year.
        """
        if not self.period_end:
            return int(self.filing_date[:4])
        year, month, day = (int(part) for part in self.period_end.split("-"))
        if month == 1 and day <= 7:
            return year - 1
        return year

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

    def list_10k_filings(
        self,
        ticker: str,
        limit: int = 3,
        *,
        fiscal_years: Collection[int] | None = None,
        cik: int | None = None,
    ) -> list[Filing]:
        """Return 10-K filings for a company, newest first.

        The SEC lists the newest filings in ``filings.recent`` and older ones in extra pages
        (``filings.files``). Big filers such as JPMorgan have thousands of non-10-K entries, so
        older 10-Ks live on those pages. Pages are fetched only while still needed.

        Args:
            ticker: Ticker used to look up the CIK and to label the filings.
            limit: How many of the newest 10-Ks to return (ignored if ``fiscal_years`` is set).
            fiscal_years: If given, return only 10-Ks whose :attr:`Filing.fiscal_year` is in
                this set (searching older pages as needed).
            cik: Skip the ticker lookup and use this CIK (for delisted companies).
        """
        resolved_cik = cik if cik is not None else self.cik_for_ticker(ticker)
        wanted = set(fiscal_years) if fiscal_years is not None else None

        data = self._get(SUBMISSIONS_URL.format(cik=resolved_cik)).json()
        found = self._tenk_rows(data["filings"]["recent"], ticker, resolved_cik)
        pages = sorted(
            data["filings"].get("files", []), key=lambda page: page["filingTo"], reverse=True
        )
        for page in pages:
            if self._satisfied(found, limit, wanted):
                break
            if wanted and int(page["filingTo"][:4]) < min(wanted):
                break  # page (and every older one) ends before the earliest wanted year
            if wanted and int(page["filingFrom"][:4]) > max(wanted) + 2:
                continue  # page starts long after the latest wanted year; look at older pages
            table = self._get(SUBMISSIONS_PAGE_URL.format(name=page["name"])).json()
            found.extend(self._tenk_rows(table, ticker, resolved_cik))

        unique = {f.accession: f for f in found}
        ordered = sorted(unique.values(), key=lambda f: f.filing_date, reverse=True)
        if wanted is not None:
            return [f for f in ordered if f.fiscal_year in wanted]
        return ordered[:limit]

    @staticmethod
    def _satisfied(found: list[Filing], limit: int, wanted: set[int] | None) -> bool:
        if wanted is None:
            return len(found) >= limit
        return wanted <= {f.fiscal_year for f in found}

    @staticmethod
    def _tenk_rows(table: dict[str, Any], ticker: str, cik: int) -> list[Filing]:
        """Extract 10-K rows from one SEC submissions table (column-oriented arrays)."""
        filings: list[Filing] = []
        for form, accession, filed, period, document in zip(
            table["form"],
            table["accessionNumber"],
            table["filingDate"],
            table["reportDate"],
            table["primaryDocument"],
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
        return filings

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
