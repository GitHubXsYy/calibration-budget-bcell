# -*- coding: utf-8 -*-
"""Convert a CBAC Markdown draft to a submission-style DOCX with python-docx.

Usage:
    python make_cbac_docx.py INPUT.md OUTPUT.docx \
        [--line-numbers] [--double-spacing] [--no-page-numbers]

CBAC/Elsevier layout defaults:
  * 3 cm margins on all sides;
  * single-column Word layout;
  * double spacing is passed explicitly for the manuscript;
  * page numbers in the footer;
  * tables use horizontal rules only (no vertical rules or shading);
  * displayed equations remain editable text and variables are italic.

The converter handles headings, paragraphs, pipe tables (including escaped
pipes), bullet/numbered lists, fenced code, block quotes, basic inline
bold/italic/code, subscripts/superscripts written as ``_{...}`` / ``^{...}``,
display equations written as ``$$ ... $$``, and ``<!-- pagebreak -->``.
"""
from __future__ import annotations

import argparse
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


SUBSCRIPT_RE = re.compile(r"(_\{[^{}]*\}|\^\{[^{}]*\})")
INLINE_RE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)")
PAGEBREAK = "<!-- pagebreak -->"


def strip_links(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)


def add_runs(paragraph, text: str, bold: bool = False, italic: bool = False,
             code: bool = False):
    """Add text, expanding _{...} / ^{...} into subscript/superscript runs."""
    if code:
        if text:
            r = paragraph.add_run(text)
            r.bold = bold or None
            r.italic = italic or None
            r.font.name = "Consolas"
            r.font.size = Pt(9)
        return
    for part in SUBSCRIPT_RE.split(text):
        if not part:
            continue
        if part.startswith("_{") and part.endswith("}"):
            r = paragraph.add_run(part[2:-1])
            r.font.subscript = True
        elif part.startswith("^{") and part.endswith("}"):
            r = paragraph.add_run(part[2:-1])
            r.font.superscript = True
        else:
            r = paragraph.add_run(part)
        if bold:
            r.bold = True
        if italic:
            r.italic = True


def add_inline(paragraph, text: str):
    text = strip_links(text)
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            add_runs(paragraph, part[2:-2], bold=True)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            add_runs(paragraph, part[1:-1], italic=True)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            add_runs(paragraph, part[1:-1], code=True)
        else:
            add_runs(paragraph, part)


# ---------------------------------------------------------------------------
# Displayed-equation handling
# ---------------------------------------------------------------------------
MATH_LETTER_RE = re.compile(r"[A-Za-z\u0370-\u03FF][A-Za-z\u0370-\u03FF\u0300-\u036f]*")
# Function/operator/metric names that stay upright.  Single-letter variables
# (F, X, S, b, m, p, ...) are italic.  Multi-letter base tokens are treated as
# names (logit, argmax, Brier, NLL, ECE, Cov, mean, ...), so they stay upright.
MATH_ROMAN = {
    "logit", "argmax", "log", "exp", "mean", "max", "min",
    "Brier", "NLL", "ECE", "Cov", "E", "N",
}


def _math_base_letter_count(token: str) -> int:
    return sum(1 for ch in token if not ("\u0300" <= ch <= "\u036f"))


def _add_math_run(paragraph, text: str, italic: bool, script: str | None = None):
    if not text:
        return
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    if italic:
        run.italic = True
    if script == "_":
        run.font.subscript = True
    elif script == "^":
        run.font.superscript = True


def _add_math_segment(paragraph, text: str, script: str | None = None):
    i = 0
    while i < len(text):
        if text[i] in "_^" and i + 1 < len(text) and text[i + 1] == "{":
            end = text.find("}", i + 2)
            if end == -1:
                _add_math_run(paragraph, text[i:], False, script)
                return
            _add_math_segment(paragraph, text[i + 2:end], text[i])
            i = end + 1
            continue

        match = MATH_LETTER_RE.match(text, i)
        if match:
            token = match.group(0)
            base_count = _math_base_letter_count(token)
            if script is not None:
                italic = base_count == 1
            elif token == "E":
                italic = False
            elif token == "N":
                rest = text[match.end():].lstrip()
                italic = not rest.startswith("(")
            else:
                italic = base_count == 1 and token not in MATH_ROMAN
            _add_math_run(paragraph, token, italic, script)
            i = match.end()
            continue

        # Digits, operators, punctuation and spaces stay upright.
        j = i + 1
        while j < len(text):
            if text[j] in "_^" and j + 1 < len(text) and text[j + 1] == "{":
                break
            if MATH_LETTER_RE.match(text, j):
                break
            j += 1
        _add_math_run(paragraph, text[i:j], False, script)
        i = j


def add_equation(paragraph, text: str):
    paragraph.paragraph_format.line_spacing = 2.0
    _add_math_segment(paragraph, text)


def split_row(row: str):
    """Split a pipe-table row, respecting escaped pipes (\\|)."""
    row = row.strip().strip("|")
    placeholder = "\uE000"
    row = row.replace(r"\|", placeholder)
    cells = [c.strip().replace(placeholder, "|") for c in row.split("|")]
    return cells


def _set_run_font(run, size_pt: float):
    run.font.size = Pt(size_pt)
    run.font.name = "Times New Roman"


def _style_table_cell(cell, text: str, size_pt: float, header: bool = False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    add_inline(p, text)
    for run in p.runs:
        _set_run_font(run, size_pt)
        if header:
            run.bold = True


def _table_font_size(n_cols: int) -> float:
    if n_cols <= 6:
        return 8.5
    if n_cols <= 9:
        return 8.0
    if n_cols <= 11:
        return 7.5
    return 7.0


def _mark_header_row(row):
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _set_table_horizontal_rules(table):
    """CBAC table style: horizontal rules only, no vertical rules or shading."""
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        if edge in ("top", "bottom", "insideH"):
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "6")
            element.set(qn("w:space"), "0")
            element.set(qn("w:color"), "000000")
        else:
            element.set(qn("w:val"), "nil")
        borders.append(element)
    tbl_pr.append(borders)


def _add_page_number_footer(doc):
    section = doc.sections[0]
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    def add_field(field_code: str):
        run = p.add_run()
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = field_code
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_end)

    p.add_run("Page ")
    add_field("PAGE")
    p.add_run(" of ")
    add_field("NUMPAGES")
    for run in p.runs:
        _set_run_font(run, 9)


def _add_line_numbers(doc):
    section = doc.sections[0]
    sect_pr = section._sectPr
    for existing in sect_pr.findall(qn("w:lnNumType")):
        sect_pr.remove(existing)
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")
    sect_pr.append(ln)


def _set_styles(doc, double_spacing: bool, space_after_pt: float = 6.0):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 2.0 if double_spacing else 1.15
    normal.paragraph_format.space_after = Pt(space_after_pt)

    for name, size in (("Title", 17), ("Heading 1", 14), ("Heading 2", 12),
                       ("Heading 3", 11.5), ("Heading 4", 11)):
        try:
            style = doc.styles[name]
        except KeyError:
            continue
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(12 if name != "Title" else 0)
        style.paragraph_format.space_after = Pt(6)
        if name == "Title":
            style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for name in ("List Bullet", "List Number"):
        try:
            style = doc.styles[name]
        except KeyError:
            continue
        style.font.name = "Times New Roman"
        style.font.size = Pt(11)

    # The default Word Title style carries a blue bottom border. A CBAC title
    # page should be plain, so remove that border.
    try:
        title_style = doc.styles["Title"]
        p_pr = title_style.element.pPr
        if p_pr is not None:
            p_bdr = p_pr.find(qn("w:pBdr"))
            if p_bdr is not None:
                p_pr.remove(p_bdr)
    except KeyError:
        pass


def convert(src: str, dst: str, line_numbers: bool = False,
            double_spacing: bool = False, page_numbers: bool = True,
            margin_cm: float = 3.0, space_after_pt: float = 6.0):
    lines = open(src, encoding="utf-8").read().splitlines()
    doc = Document()
    _set_styles(doc, double_spacing, space_after_pt)

    section = doc.sections[0]
    section.top_margin = Cm(margin_cm)
    section.bottom_margin = Cm(margin_cm)
    section.left_margin = Cm(margin_cm)
    section.right_margin = Cm(margin_cm)

    i = 0
    while i < len(lines):
        line = lines[i]

        if line.strip() == PAGEBREAK:
            doc.add_page_break()
            i += 1
            continue

        # A display equation is written as $$ ... $$ on one line. It is kept as
        # editable text (not an image) and centred, with the source Markdown
        # still readable in the repository.
        stripped = line.strip()
        if len(stripped) > 4 and stripped.startswith("$$") and stripped.endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_together = True
            add_equation(p, stripped[2:-2].strip())
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if line.strip().startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run("\n".join(code))
            r.font.name = "Consolas"
            r.font.size = Pt(8)
            continue

        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            if len(rows) >= 2:
                if doc.paragraphs:
                    doc.paragraphs[-1].paragraph_format.keep_with_next = True
                header = split_row(rows[0])
                data = [split_row(r) for r in rows[2:]]
                n_cols = len(header)
                font_size = _table_font_size(n_cols)
                table = doc.add_table(rows=1, cols=n_cols)
                table.style = "Normal Table"
                _set_table_horizontal_rules(table)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                table.autofit = True
                if all(not h.strip() for h in header):
                    table._tbl.remove(table.rows[0]._tr)
                else:
                    for j, h in enumerate(header):
                        _style_table_cell(table.rows[0].cells[j], h, font_size, header=True)
                    _mark_header_row(table.rows[0])
                for row in data:
                    cells = table.add_row().cells
                    for j in range(n_cols):
                        val = row[j] if j < len(row) else ""
                        _style_table_cell(cells[j], val, font_size)
                # Keep rows from splitting and keep short tables on one page where possible.
                for ridx, trow in enumerate(table.rows):
                    tr_pr = trow._tr.get_or_add_trPr()
                    cant = OxmlElement("w:cantSplit")
                    cant.set(qn("w:val"), "true")
                    tr_pr.append(cant)
                    if ridx < len(table.rows) - 1:
                        for cell in trow.cells:
                            for para in cell.paragraphs:
                                para.paragraph_format.keep_with_next = True
                # A little space after the table
                doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue

        m = re.match(r"^(#+)\s+(.*)", line)
        if m:
            level = min(len(m.group(1)) - 1, 9)
            doc.add_heading(strip_links(m.group(2)), level=level)
            i += 1
            continue

        if line.startswith(">"):
            text = []
            while i < len(lines) and lines[i].startswith(">"):
                text.append(lines[i].lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(4)
            add_inline(p, " ".join(t for t in text if t))
            for run in p.runs:
                run.italic = True
                if run.font.color.rgb is None:
                    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            continue

        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, line[2:])
            i += 1
            continue

        if re.match(r"^\d+\.\s", line):
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, re.sub(r"^\d+\.\s", "", line))
            i += 1
            continue

        if line.startswith("---") or line.startswith("***"):
            i += 1
            continue

        para = []
        while (i < len(lines) and lines[i].strip()
               and not lines[i].startswith(("#", "|", ">", "- ", "```", "---"))
               and not re.match(r"^\d+\.\s", lines[i])
               and lines[i].strip() != PAGEBREAK):
            para.append(lines[i].strip())
            i += 1
        if para:
            p = doc.add_paragraph()
            add_inline(p, " ".join(para))
        else:
            p = doc.add_paragraph()
            add_inline(p, line.strip())
            i += 1

    if line_numbers:
        _add_line_numbers(doc)
    if page_numbers:
        _add_page_number_footer(doc)

    doc.save(dst)
    print("saved", dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--line-numbers", action="store_true")
    parser.add_argument("--double-spacing", action="store_true")
    parser.add_argument("--no-page-numbers", action="store_true")
    parser.add_argument("--margin-cm", type=float, default=3.0,
                        help="Page margin in cm (default 3.0 for CBAC).")
    parser.add_argument("--space-after", type=float, default=6.0,
                        help="Paragraph space after in points (default 6.0).")
    args = parser.parse_args()
    convert(args.input, args.output, line_numbers=args.line_numbers,
            double_spacing=args.double_spacing,
            page_numbers=not args.no_page_numbers,
            margin_cm=args.margin_cm,
            space_after_pt=args.space_after)
