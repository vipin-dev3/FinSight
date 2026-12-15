"""Tests for HTML cleaning and 10-K item splitting."""

from __future__ import annotations

from finsight.ingestion.parser import html_to_text, split_sections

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
