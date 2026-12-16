"""Small text helpers shared by retrieval and evaluation."""

from __future__ import annotations

import re

# Thousands separators inside numbers: "1,234,567" -> "1234567".
_COMMA_IN_NUMBER = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric tokens with thousands separators removed.

    Currency signs, brackets, percent signs and table pipes are dropped, so the PDF text
    ``"Net sales 394,328"`` and the HTML table row ``"Net sales | $394,328"`` give the same tokens.
    """
    return _TOKEN.findall(_COMMA_IN_NUMBER.sub("", text.lower()))
