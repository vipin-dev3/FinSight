"""Tests for the fiscal-year label of a Filing."""

from __future__ import annotations

import pytest

from finsight.ingestion.edgar import Filing


def make(period_end: str, filing_date: str = "2024-02-20") -> Filing:
    return Filing("T", 1, "0000000001-24-000001", "10-K", filing_date, period_end, "x.htm")


@pytest.mark.parametrize(
    ("period_end", "expected"),
    [
        ("2023-01-01", 2022),  # J&J FY2022 (52/53-week year ending in early January)
        ("2022-01-02", 2021),  # J&J FY2021
        ("2023-01-28", 2023),  # retailers ending late January keep the period-end year
        ("2019-02-02", 2019),
        ("2019-12-28", 2019),
        ("2023-12-31", 2023),
        ("", 2024),  # falls back to the filing year
    ],
)
def test_fiscal_year_label(period_end: str, expected: int) -> None:
    assert make(period_end).fiscal_year == expected
