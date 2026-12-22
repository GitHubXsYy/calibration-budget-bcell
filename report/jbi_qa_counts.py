#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Word / character counts for the JBI manuscript and highlights."""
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
    print("abstract_words", words(abstract))

    # SoS: table rows under the Statement of Significance heading.
    si = next(i for i, l in enumerate(lines) if l.startswith("**Table: Statement of Significance."))
    ei = next(i for i in range(si + 1, len(lines)) if lines[i].startswith("## 2."))
    sos_lines = [l for l in lines[si + 1:ei] if l.startswith("|") and "---" not in l]
    sos_all = "\n".join(sos_lines)
    sos_content = "\n".join(l.split("|", 2)[2] for l in sos_lines if l.count("|") >= 3)
    print("sos_words_including_labels", words(sos_all))
    print("sos_words_content", words(sos_content))

    # Body: sections 1-6, including headings, excluding tables, table captions,
    # figure legends, SoS and the References/Declarations/Figure legends.
    body_start = next(i for i, l in enumerate(lines) if l.startswith("## 1."))
    body_end = next(i for i, l in enumerate(lines) if l.startswith("## Declarations"))
    body = []
    for i in range(body_start, body_end):
        l = lines[i]
        if l.startswith("|"):
            continue
        if l.startswith("**Table"):
            continue
        if l.startswith("**Figure"):
            continue
        if si <= i < ei:
            continue
        body.append(l)
    print("body_words_excluding_tables_captions_legends_SoS", words("\n".join(body)))
    # Same plus SoS including row labels (the JBI "including SoS" number).
    print("body_words_including_SoS", words("\n".join(body)) + words(sos_all))

    # Display items and references.
    print("main_figure_legends", len([l for l in lines if l.startswith("**Figure ")]))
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
