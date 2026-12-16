"""Turn raw SEC filing HTML into clean text and split it into 10-K "Items"."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup
from bs4.element import NavigableString

#: Human-readable titles for the 10-K items we care about (used as metadata).
ITEM_TITLES: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "AR": "Annual report content (MD&A and financial statements)",
    "COVER": "Cover page",
}

#: Pseudo-section for "wrapper" 10-Ks (many banks) whose Items 7 and 8 only point to pages
#: that appear after Item 15.
ANNUAL_REPORT = "AR"

#: Items indexed by default: the ones analysts actually ask about.
DEFAULT_SECTIONS: frozenset[str] = frozenset({"COVER", "1", "1A", "2", "3", "5", "7", "7A", "8"})
COVER = "COVER"

# A heading is a line that starts with "Item <number><letter?>" and is short overall.
# The length cap avoids treating cross-references inside sentences as headings.
_ITEM_RE = re.compile(
    r"(?im)^[ \t]*item[ \t]*(\d{1,2}[abc]?)(?!\d)[ \t]*[.:\-\u2013\u2014]?[ \t]*(.{0,300})$"
)
_BLOCK_TAGS = ["p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]


def html_to_text(html: str) -> str:
    """Convert filing HTML to plain text.

    Removes scripts, styles and hidden inline-XBRL metadata, turns each table row into
    one ``cell | cell | cell`` line (so numbers stay next to their labels) and puts every
    block element on its own line.
    """
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^ix:header$", re.I)):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        if not getattr(tag, "decomposed", False):
            tag.decompose()

    # Innermost tables only: replacing nested tables twice would corrupt the tree.
    for table in [t for t in soup.find_all("table") if t.find("table") is None]:
        rows: list[str] = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if cells:
                rows.append(_tidy_row(" | ".join(cells)))
        table.replace_with(NavigableString("\n" + "\n".join(rows) + "\n"))

    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_after(NavigableString("\n"))

    text = soup.get_text(" ").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    # "Item" and its number are sometimes split across lines.
    return re.sub(r"(?im)^(item)\s*\n+\s*(\d)", r"\1 \2", text)


def _tidy_row(row: str) -> str:
    """Re-attach currency symbols, closing parentheses and percent signs to their numbers."""
    row = re.sub(r"\$ \| ", "$", row)
    row = re.sub(r" \| \)", ")", row)
    return re.sub(r" \| %", "%", row)


def _is_cross_reference(text: str, match: re.Match[str]) -> bool:
    """True if an "Item N" line is really part of a sentence, not a section heading.

    Two patterns seen in real filings:
    * the rest of the line continues in lower case ("Item 8 of this report", "Item 1, 1A");
    * the line is just "Item 8" because a hyperlink sits in its own block, and the sentence
      goes on in the next line ("Item 8" / "of this" / "report.").
    Real headings continue with a capitalised title (or nothing, with the title on the next line).
    """
    rest = match.group(2).strip()
    if rest and (rest[0].islower() or rest[0] in ",;)"):
        return True
    if not rest:
        following = text[match.end() : match.end() + 300].split("\n")
        next_line = next((line.strip() for line in following if line.strip()), "")
        return next_line[:1].islower()
    return False


def _heading_runs(text: str) -> list[tuple[str, int]]:
    """Return ``(item_id, start_offset)`` for each run of headings of the same item.

    Some filings (Microsoft's, for example) repeat a bare "Item 7" line at the top of every
    page. Consecutive headings of the same item are therefore merged into one run that
    starts at the first of them; otherwise each page would count as its own tiny section.
    Cross-reference lines (see :func:`_is_cross_reference`) are ignored.
    """
    runs: list[tuple[str, int]] = []
    for match in _ITEM_RE.finditer(text):
        if _is_cross_reference(text, match):
            continue
        item = match.group(1).upper()
        if runs and runs[-1][0] == item:
            continue
        runs.append((item, match.start()))
    return runs


def split_sections(text: str, keep: frozenset[str] | None = None) -> dict[str, str]:
    """Split 10-K text into ``{item_id: body}`` (for example ``"1A"`` -> risk factors).

    The table of contents also contains "Item X" lines, but those spans are tiny, so for
    every item we keep the *longest* span between its heading and the next different item.
    Repeated running headers inside a section are merged (see :func:`_heading_runs`).

    Args:
        text: Output of :func:`html_to_text`.
        keep: If given, only these item ids are returned.
    """
    runs = _heading_runs(text)
    best: dict[str, str] = {}
    for i, (item, start) in enumerate(runs):
        end = runs[i + 1][1] if i + 1 < len(runs) else len(text)
        body = text[start:end].strip()
        if len(body) > len(best.get(item, "")):
            best[item] = body
    if keep is not None:
        best = {k: v for k, v in best.items() if k in keep}
    return best


def cover_page(text: str, min_words: int = 30) -> str:
    """The text before the first "Item" heading: company name, address, tickers, share counts.

    Returns an empty string if it is shorter than ``min_words`` (a stray table-of-contents line).
    """
    runs = _heading_runs(text)
    if not runs:
        return ""
    cover = text[: runs[0][1]].strip()
    return cover if len(cover.split()) >= min_words else ""


def describe_headings(text: str) -> list[tuple[str, int, int]]:
    """Debug helper: ``(item_id, line_number, words_in_span)`` for every heading run."""
    runs = _heading_runs(text)
    rows: list[tuple[str, int, int]] = []
    for i, (item, start) in enumerate(runs):
        end = runs[i + 1][1] if i + 1 < len(runs) else len(text)
        rows.append((item, text.count("\n", 0, start) + 1, len(text[start:end].split())))
    return rows


def select_sections(
    text: str,
    keep: frozenset[str] = DEFAULT_SECTIONS,
    *,
    min_item_words: int = 250,
    min_tail_words: int = 1000,
) -> tuple[dict[str, str], bool]:
    """Pick the sections to index, handling "wrapper" filings.

    Some filers (JPMorgan and other banks) use Items 7 and 8 only as cross-references such as
    "appears on pages 46-160"; the real MD&A and financial statements come after Item 15 with
    no Item heading. If Item 7 or Item 8 is a tiny stub and some non-indexed item holds a large
    body (the longest span, which runs to the end of the document), that body is added as the
    pseudo-section ``AR``.

    Returns:
        ``(sections, used_wrapper_fallback)``.
    """
    all_sections = split_sections(text)
    selected = {k: v for k, v in all_sections.items() if k in keep}
    if COVER in keep:
        cover = cover_page(text)
        if cover:
            selected[COVER] = cover
    stubs = [k for k in ("7", "8") if k in selected and len(selected[k].split()) < min_item_words]
    if not stubs:
        return selected, False
    others = {k: v for k, v in all_sections.items() if k not in keep}
    if not others:
        return selected, False
    tail = others[max(others, key=lambda k: len(others[k].split()))]
    if len(tail.split()) < min_tail_words:
        return selected, False
    selected[ANNUAL_REPORT] = tail
    return selected, True
