"""Tests for HTML cleaning and 10-K item splitting."""

from __future__ import annotations

from finsight.ingestion.parser import (
    DEFAULT_SECTIONS,
    describe_headings,
    html_to_text,
    select_sections,
    split_sections,
)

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


def running_header_html(pages_per_item: int = 4) -> str:
    """A filing that repeats a bare 'Item N' line at the top of every page (like Microsoft's)."""
    filler = " ".join(["business revenue customers products"] * 6)

    def pages(item: str, title: str, tag: str) -> str:
        out = f"<div>Item {item}. {title}</div>"
        for page in range(pages_per_item):
            out += f"<div>Item {item}</div><p>{tag} page {page} marker{tag}{page}. {filler}</p>"
        return out

    toc = "".join(f"<div>Item {i}</div>" for i in ("1", "1A", "7"))
    return (
        "<html><body>"
        f"<div>TABLE OF CONTENTS</div>{toc}"
        + pages("1", "Business", "BIZ")
        + pages("1A", "Risk Factors", "RISK")
        + pages("7", "Management's Discussion and Analysis", "MDA")
        + "</body></html>"
    )


def test_running_page_headers_do_not_split_a_section() -> None:
    sections = split_sections(html_to_text(running_header_html()))
    for page in range(4):
        assert f"markerBIZ{page}" in sections["1"]
        assert f"markerRISK{page}" in sections["1A"]
        assert f"markerMDA{page}" in sections["7"]


def test_running_headers_do_not_leak_into_neighbouring_sections() -> None:
    sections = split_sections(html_to_text(running_header_html()))
    assert "markerRISK0" not in sections["1"]
    assert "markerMDA0" not in sections["1A"]


def test_describe_headings_merges_runs() -> None:
    rows = describe_headings(html_to_text(running_header_html()))
    items = [item for item, _line, _words in rows]
    # table of contents (1, 1A, 7) followed by one run per real section
    assert items == ["1", "1A", "7", "1", "1A", "7"]
    assert rows[-1][2] > 100  # the last run holds all four pages of Item 7


def test_cross_reference_lines_are_not_headings() -> None:
    """General Mills style: 'Item 8' and 'of this report' end up on separate lines."""
    filler = " ".join(["biscuits cereal yogurt snacks"] * 8)
    html = (
        "<div>Item 1. Business</div>"
        f"<p>{filler} FIRSTPART</p>"
        "<div>Financial Statements in</div><div>Item 8</div><div>of this</div><div>report.</div>"
        f"<p>{filler} SECONDPART</p>"
        "<div>Item 1 of this report). Divestiture loss totaled $54 million in fiscal 2021.</div>"
        "<div>Item 1B, 2, 3, 4</div>"
        f"<p>{filler} THIRDPART</p>"
        "<div>Item 1A. Risk Factors</div>"
        f"<p>{filler} RISKS</p>"
    )
    sections = split_sections(html_to_text(html))
    assert set(sections) == {"1", "1A"}
    for marker in ("FIRSTPART", "SECONDPART", "THIRDPART"):
        assert marker in sections["1"]
    assert "RISKS" not in sections["1"]


def test_long_heading_titles_are_accepted() -> None:
    """Costco style: a long title after 'Item 7' (more than 120 characters)."""
    filler = " ".join(["membership warehouse sales"] * 12)
    title = (
        "Item 7\u2014Management's Discussion and Analysis of Financial Conditions and Results of "
        "Operations (amounts in millions, except per share, share, membership fee, and "
        "warehouse count data)"
    )
    html = (
        f"<div>Item 6\u2014Reserved</div><p>{filler} SELECTED</p>"
        f"<div>{title}</div><p>{filler} MDATEXT</p>"
        f"<div>Item 7A\u2014Quantitative and Qualitative Disclosures About Market Risk</div>"
        f"<p>{filler} MARKETRISK</p>"
    )
    sections = split_sections(html_to_text(html))
    assert "MDATEXT" in sections["7"]
    assert "MDATEXT" not in sections["6"]
    assert "MARKETRISK" in sections["7A"]


def cover_html() -> str:
    cover = " ".join(["Acme Corporation annual report cover page registrant telephone"] * 6)
    return (
        "<html><body>"
        f"<p>{cover} COVERMARK</p>"
        "<div>Indicate by check mark pursuant to</div>"
        "<div>Item 405 of Regulation S-K is not contained herein.</div>"
        "<div>Table of Contents</div><div>Item 1. Business</div><div>Item 1A. Risk Factors</div>"
        "<div>Item 1. Business</div><p>" + " ".join(["widgets"] * 40) + "</p>"
        "<div>Item 1A. Risk Factors</div><p>" + " ".join(["risks"] * 40) + "</p>"
        "</body></html>"
    )


def test_cover_page_is_its_own_section() -> None:
    sections, _ = select_sections(html_to_text(cover_html()))
    assert "COVER" in sections
    assert "COVERMARK" in sections["COVER"]
    assert "Item 405 of Regulation S-K" in sections["COVER"]  # not mistaken for a heading
    assert "widgets" not in sections["COVER"]
    assert set(sections) == {"COVER", "1", "1A"}


def test_no_cover_section_when_nothing_precedes_the_first_heading() -> None:
    sections, _ = select_sections(html_to_text(wrapper_html()))
    assert "COVER" not in sections


def test_default_sections_include_cover_and_minor_items() -> None:
    assert {"COVER", "2", "3", "5"} <= DEFAULT_SECTIONS


def test_items_2_3_and_5_are_extracted() -> None:
    filler = " ".join(["detail"] * 30)
    html = (
        "<div>Item 1. Business</div><p>" + filler + "</p>"
        "<div>Item 2. Properties</div><p>" + filler + " PROPS</p>"
        "<div>Item 3. Legal Proceedings</div><p>" + filler + " LEGAL</p>"
        "<div>Item 5. Market for Registrant's Common Equity</div><p>" + filler + " DIVIDEND</p>"
        "<div>Item 7. Management's Discussion</div><p>" + filler + "</p>"
    )
    sections, _ = select_sections(html_to_text(html))
    assert "PROPS" in sections["2"] and "LEGAL" in sections["3"] and "DIVIDEND" in sections["5"]
