"""Building reranker training data from the demo corpus (questions, negatives, splits)."""

from __future__ import annotations

import json
import random
import zlib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from finsight.eval.matching import Fingerprint, is_hit, overlap
from finsight.retrieval.types import SearchHit
from finsight.schemas import ChatMessage
from finsight.textutil import tokenize

#: Company names for the demo tickers (questions read more naturally with a name than a ticker).
COMPANY_NAMES = {
    "AAPL": "Apple",
    "JPM": "JPMorgan Chase",
    "JNJ": "Johnson & Johnson",
    "AMZN": "Amazon",
    "KO": "Coca-Cola",
}

#: Share of training chunks drawn from each section (statements and MD&A matter most).
DEFAULT_QUOTAS = {
    "1A": 0.22, "7": 0.25, "8": 0.25, "1": 0.12, "AR": 0.08,
    "2": 0.02, "3": 0.02, "5": 0.02, "7A": 0.02,
}  # fmt: skip

SYSTEM_PROMPT = (
    "You write realistic questions that an equity research analyst would ask about a company's "
    "annual report (Form 10-K). You answer with JSON only."
)

USER_TEMPLATE = """Company: {name}, fiscal year {year}. Section: {section}.

Passage from the 10-K:
<<<
{text}
>>>

Write 3 questions whose answer is supported by this passage:
1. "specific": a precise factual question about a detail in the passage.
2. "analyst": an abstract, analyst-style question (for example about drivers, risks, trends, \
performance or financial health) that does NOT reuse the passage's key phrases. \
Use different wording.
3. "numeric": a question that needs figures from the passage. If the passage has no numbers, write \
another abstract question and still label it "numeric".

Rules: mention the company or the fiscal year in each question; each question must be answerable \
from this passage alone; do not copy phrases of more than five words from the passage.
Return ONLY JSON: {{"questions": [{{"type": "specific", "question": "..."}}, \
{{"type": "analyst", "question": "..."}}, {{"type": "numeric", "question": "..."}}]}}"""


def build_prompt(name: str, year: int, section_title: str, text: str) -> list[ChatMessage]:
    """Chat messages asking an LLM for three questions about ``text``."""
    user = USER_TEMPLATE.format(name=name, year=year, section=section_title, text=text)
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user),
    ]


def parse_questions(raw: str) -> list[dict[str, str]]:
    """Extract ``[{"type": ..., "question": ...}]`` from an LLM reply (tolerates code fences)."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return []
    try:
        data: Any = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return []
    items = data.get("questions") if isinstance(data, dict) else None
    result: list[dict[str, str]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        question, kind = item.get("question"), item.get("type", "")
        if isinstance(question, str) and isinstance(kind, str):
            result.append({"type": kind.strip().lower(), "question": question.strip()})
    return result


def copies_passage(question: str, passage: str, n: int = 6) -> bool:
    """True if the question repeats ``n`` consecutive words of the passage."""
    q_tokens = tokenize(question)
    p_tokens = tokenize(passage)
    if len(q_tokens) < n or len(p_tokens) < n:
        return False
    grams = {tuple(p_tokens[i : i + n]) for i in range(len(p_tokens) - n + 1)}
    return any(tuple(q_tokens[i : i + n]) in grams for i in range(len(q_tokens) - n + 1))


def filter_questions(
    questions: Iterable[dict[str, str]], passage: str, *, min_chars: int = 20, max_chars: int = 300
) -> list[dict[str, str]]:
    """Keep well-formed, distinct questions that do not copy the passage."""
    seen: set[str] = set()
    kept: list[dict[str, str]] = []
    for item in questions:
        question = item["question"]
        key = " ".join(tokenize(question))
        if not (min_chars <= len(question) <= max_chars) or not question.endswith("?"):
            continue
        if key in seen or copies_passage(question, passage):
            continue
        seen.add(key)
        kept.append(item)
    return kept


def sample_chunks(
    chunks: Sequence[SearchHit],
    n: int,
    *,
    quotas: dict[str, float] | None = None,
    seed: int = 0,
    min_words: int = 60,
) -> list[SearchHit]:
    """Random sample of ``n`` chunks following per-section quotas (shortfalls are refilled)."""
    rng = random.Random(seed)
    quotas = quotas or DEFAULT_QUOTAS
    by_section: dict[str, list[SearchHit]] = defaultdict(list)
    for chunk in chunks:
        if len(chunk.text.split()) >= min_words:
            by_section[str(chunk.metadata.get("section"))].append(chunk)
    chosen: list[SearchHit] = []
    for section, share in quotas.items():
        pool = by_section.get(section, [])
        chosen.extend(rng.sample(pool, min(len(pool), round(n * share))))
    taken = {c.id for c in chosen}
    rest = [c for pool in by_section.values() for c in pool if c.id not in taken]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, n - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:n]


def is_contaminated(chunk: Fingerprint, evidence: Iterable[Fingerprint]) -> bool:
    """True if a training chunk overlaps benchmark gold evidence (in either direction)."""
    for gold in evidence:
        if is_hit(overlap(gold, chunk)) or overlap(chunk, gold).char_fraction >= 0.5:
            return True
    return False


def _is_neighbour(a: SearchHit, b: SearchHit) -> bool:
    ma, mb = a.metadata, b.metadata
    return (
        ma.get("accession") == mb.get("accession")
        and ma.get("section") == mb.get("section")
        and abs(int(ma.get("chunk_index", -99)) - int(mb.get("chunk_index", 99))) <= 1
    )


def mine_negatives(
    candidates: Sequence[SearchHit],
    positive: SearchHit,
    *,
    rng: random.Random,
    k: int = 4,
    skip_top: int = 2,
    max_overlap: float = 0.3,
) -> list[SearchHit]:
    """Hard negatives: highly ranked chunks of the same filing that do not answer the question.

    Excluded: the positive itself, its neighbours (they often continue the same passage), and
    near-duplicates of it. The ``skip_top`` best remaining candidates are also skipped, because
    the likeliest unlabelled correct answers sit there.
    """
    positive_fp = Fingerprint.from_text(positive.text)
    usable: list[SearchHit] = []
    for candidate in candidates:
        if candidate.id == positive.id or _is_neighbour(candidate, positive):
            continue
        if overlap(positive_fp, Fingerprint.from_text(candidate.text)).char_fraction >= max_overlap:
            continue
        usable.append(candidate)
    pool = usable[skip_top:]
    rng.shuffle(pool)
    return pool[:k]


def is_validation(accession: str, fraction: float = 0.15) -> bool:
    """Deterministic validation membership by filing (a filing is never in both sets)."""
    return (zlib.crc32(accession.encode()) % 1000) / 1000 < fraction
