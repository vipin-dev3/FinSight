"""Tests for HTML cleaning and 10-K item splitting."""

from __future__ import annotations

from finsight.ingestion.parser import html_to_text, select_sections, split_sections

from .conftest import SAMPLE_HTML


def test_removes_hidden_and_non_content() -> None:
    text = html_to_text(SAMPLE_HTML)
    assert "HIDDENXBRLTEXT" not in text
    assert "INVISIBLETEXT" not in text
    assert "color: red" not in text


def test_tables_become_pipe_rows_with_tidy_numbers() -> None:
    text = html_to_text(SAMPLE_HTML)
    assert "Net revenue | $4,200 | $3,890" in text
    assert "Operating margin | 14.5% | 13.1%" in text
    assert "Net loss | (120)" in text


def test_split_item_heading_across_lines() -> None:
    text = html_to_text("<div>Item</div><div>1A.</div><p>Risk text goes here.</p>")
    assert "Item 1A." in text


def test_sections_skip_table_of_contents() -> None:
    sections = split_sections(html_to_text(SAMPLE_HTML))
    assert set(sections) == {"1", "1A", "7", "8"}
    assert "twelve thousand" in sections["1"]
    assert "limited number of suppliers" in sections["1A"]
    assert "Net revenue increased" in sections["7"]
    assert "supply chain" not in sections["1"]


def test_cross_reference_does_not_split_a_section() -> None:
    sections = split_sections(html_to_text(SAMPLE_HTML))
    assert "In Item 7 of this report" in sections["1A"]


def test_keep_filter() -> None:
    sections = split_sections(html_to_text(SAMPLE_HTML), keep=frozenset({"1A"}))
    assert list(sections) == ["1A"]


def test_no_items_returns_empty() -> None:
    assert split_sections("just some text\nwithout headings") == {}


def wrapper_html(tail_paragraphs: int = 40) -> str:
    """A bank-style 10-K: Items 7, 7A and 8 only point to pages that follow Item 15."""
    filler = " ".join(["loans deposits revenue margin"] * 12)
    body = "".join(
        f"<p>Net interest income discussion paragraph {i}. {filler}</p>"
        for i in range(tail_paragraphs)
    )
    risk = " ".join(["risk"] * 60)
    return (
        "<html><body>"
        f"<div>Item 1. Business</div><p>{risk} business</p>"
        f"<div>Item 1A. Risk Factors</div><p>{risk}</p>"
        "<div>Item 7. Management's Discussion and Analysis.</div>"
        "<p>Management's discussion appears on pages 46-160.</p>"
        "<div>Item 7A. Quantitative and Qualitative Disclosures About Market Risk.</div>"
        "<p>Refer to the Market Risk Management section on pages 133-142.</p>"
        "<div>Item 8. Financial Statements and Supplementary Data.</div>"
        "<p>The statements appear on pages 162-314.</p>"
        "<div>Item 9. Changes in and Disagreements With Accountants.</div><p>None.</p>"
        "<div>Item 15. Exhibits and Financial Statement Schedules.</div><p>See exhibit index.</p>"
        f"<div>Management's discussion and analysis</div>{body}"
        "</body></html>"
    )


def test_wrapper_filing_gets_annual_report_section() -> None:
    sections, used = select_sections(html_to_text(wrapper_html()))
    assert used is True
    assert "AR" in sections
    assert "Net interest income discussion paragraph 39" in sections["AR"]
    assert len(sections["7"].split()) < 250  # the stub is still there


def test_normal_filing_does_not_use_fallback() -> None:
    sections, used = select_sections(html_to_text(SAMPLE_HTML))
    assert used is False
    assert "AR" not in sections


def test_small_tail_is_not_treated_as_annual_report() -> None:
    sections, used = select_sections(html_to_text(wrapper_html(tail_paragraphs=2)))
    assert used is False
    assert "AR" not in sections
