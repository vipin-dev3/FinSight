"""Parse every cached filing (no network, no embeddings) and report chunks per section.

Use it as a regression check for parser changes: run once before and once after a change,
then compare.

Usage:
    python scripts/section_report.py --out data/section_report_before.json
    python scripts/section_report.py --out data/section_report_after.json \
        --compare data/section_report_before.json
    python scripts/section_report.py --headings data/raw/GIS/<accession>.html   # debug one filing
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finsight.config import get_settings
from finsight.ingestion.chunker import chunk_text
from finsight.ingestion.parser import html_to_text, select_sections, split_sections

MIN_WORDS = 10  # same threshold build_chunks uses


def analyse(path: Path) -> dict[str, int]:
    """Number of chunks per section for one cached filing."""
    text = html_to_text(path.read_text(encoding="utf-8", errors="replace"))
    sections, used_wrapper = select_sections(text)
    counts = {
        item: len([c for c in chunk_text(body) if len(c.split()) >= MIN_WORDS])
        for item, body in sections.items()
    }
    counts["_wrapper"] = int(used_wrapper)
    return counts


def main() -> None:
    """Build the report, optionally compare with an earlier one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(get_settings().data_dir / "raw"))
    parser.add_argument("--out")
    parser.add_argument("--compare")
    parser.add_argument("--headings", help="print heading runs of ONE cached filing and exit")
    args = parser.parse_args()

    if args.headings:
        from finsight.ingestion.parser import describe_headings  # needs patch 1E

        text = html_to_text(Path(args.headings).read_text(encoding="utf-8", errors="replace"))
        print(f"{'item':6} {'line':>7} {'words':>8}")
        for item, line, words in describe_headings(text):
            print(f"{item:6} {line:7d} {words:8d}")
        print("sections:", {k: len(v.split()) for k, v in split_sections(text).items()})
        return

    report = {
        f"{p.parent.name}/{p.stem}": analyse(p) for p in sorted(Path(args.raw_dir).glob("*/*.html"))
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    if args.compare:
        before = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        changed = {k: (before.get(k), v) for k, v in report.items() if before.get(k) != v}
        print(f"{len(changed)} of {len(report)} filings changed")
        for key, (old, new) in changed.items():
            print(f"\n{key}\n  before: {old}\n  after:  {new}")
    else:
        for key, counts in report.items():
            print(key, counts)


if __name__ == "__main__":
    main()
