#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Word / character counts for the CBAC manuscript and highlights."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MS = ROOT / "paper" / "manuscript.md"
HL = ROOT / "paper" / "highlights.md"


def words(text: str) -> int:
    # Same convention used for the Step 2 counts: alphanumeric tokens,
    # internal hyphen/apostrophe allowed.
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text))


def main():
    lines = MS.read_text(encoding="utf-8").splitlines()
    # Abstract: lines between "## Abstract" and "**Keywords:**".
    ai = next(i for i, l in enumerate(lines) if l.strip() == "## Abstract")
    kidx = next(i for i, l in enumerate(lines) if l.startswith("**Keywords:**"))
    abstract = "\n".join(lines[ai + 1:kidx]).strip()
    abstract = re.sub(r"\*\*[^*]+\*\*", "", abstract)
    print("abstract_words_whitespace", len(abstract.split()))
    print("abstract_words_regex", words(abstract))

    # Body: sections 1-5, including headings, excluding tables, table captions,
    # table notes, figure legends and the declarations/references.
    body_start = next(i for i, l in enumerate(lines) if l.startswith("## 1."))
    body_end = next(i for i, l in enumerate(lines) if l.startswith("## CRediT"))
    body = []
    for i in range(body_start, body_end):
        l = lines[i]
        if l.startswith("|"):
            continue
        if l.startswith("**Table"):
            continue
        if l.startswith("*Notes.*"):
            continue
        if l.startswith("**Figure"):
            continue
        body.append(l)
    print("body_words_excluding_tables_captions_notes_legends", words("\n".join(body)))

    # Display items and references.
    print("main_figure_legends", len([l for l in lines if l.startswith("**Fig. ")]))
    print("main_table_captions", len([l for l in lines if l.startswith("**Table ")]))
    print("references", len([l for l in lines if re.match(r"^\d+\. ", l)]))

    # Chinese characters in main manuscript.
    cjk = re.findall(r"[\u4e00-\u9fff]", MS.read_text(encoding="utf-8"))
    print("cjk_chars_main", len(cjk))

    # Highlights.
    if HL.exists():
        hl = HL.read_text(encoding="utf-8")
        bullets = [l for l in hl.splitlines() if l.strip().startswith(("-", "*"))]
        print("highlights", len(bullets),
              "max_chars", max(len(b.lstrip("-* ").strip()) for b in bullets) if bullets else 0)


if __name__ == "__main__":
    main()
