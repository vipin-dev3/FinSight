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
}

#: Items indexed by default: the ones analysts actually ask about.
DEFAULT_SECTIONS: frozenset[str] = frozenset({"1", "1A", "7", "7A", "8"})

# A heading is a line that starts with "Item <number><letter?>" and is short overall.
# The length cap avoids treating cross-references inside sentences as headings.
_ITEM_RE = re.compile(
    r"(?im)^[ \t]*item[ \t]*(\d{1,2}[abc]?)[ \t]*[.:\-\u2013\u2014]?[ \t]*(.{0,120})$"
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


def split_sections(text: str, keep: frozenset[str] | None = None) -> dict[str, str]:
    """Split 10-K text into ``{item_id: body}`` (for example ``"1A"`` -> risk factors).

    The table of contents also contains "Item X" lines, but those spans are tiny, so for
    every item we keep the *longest* span between its heading and the next heading.

    Args:
        text: Output of :func:`html_to_text`.
        keep: If given, only these item ids are returned.
    """
    matches = list(_ITEM_RE.finditer(text))
    best: dict[str, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.start() : end].strip()
        item = match.group(1).upper()
        if len(body) > len(best.get(item, "")):
            best[item] = body
    if keep is not None:
        best = {k: v for k, v in best.items() if k in keep}
    return best
