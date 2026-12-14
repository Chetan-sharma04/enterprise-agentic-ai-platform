"""Executive report exporters converting Markdown agent outputs to PDF and Word (.docx)."""

from __future__ import annotations

import io
import re
from typing import Any

from docx import Document
from docx.shared import Pt, RGBColor
from fpdf import FPDF


def _pdf_safe_text(text: str) -> str:
    """Normalize common Unicode punctuation for Latin-1 core PDF fonts."""
    replacements = {
        "\u2014": "--",  # em dash
        "\u2013": "-",  # en dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u20b9": "INR ",
        "\u00a0": " ",
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", "replace").decode("latin-1")


def _strip_inline_markdown(text: str) -> str:
    """Strip inline Markdown markers (`**`, `*`, `` ` ``) while preserving readable text."""
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned.strip()


def _add_formatted_runs(paragraph: Any, text: str) -> None:
    """Render `**bold**` and inline `` `code` `` spans into a python-docx paragraph."""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            run = paragraph.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            run = paragraph.add_run(tok[1:-1])
            run.font.name = "Courier New"
            run.font.size = Pt(9.5)
        else:
            paragraph.add_run(tok)


class _EAAPReportPDF(FPDF):
    """Custom FPDF report layout with header banner and page footer."""

    def __init__(self, doc_title: str) -> None:
        super().__init__()
        self._doc_title = _pdf_safe_text(doc_title)

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(79, 70, 229)
        self.cell(0, 6, "Enterprise Agentic AI Platform (EAAP)", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()} | {self._doc_title[:60]}", align="C")


def markdown_to_pdf_bytes(markdown_text: str, *, title: str = "EAAP Executive Report") -> bytes:
    """Render Markdown analysis into a formatted PDF byte stream."""
    pdf = _EAAPReportPDF(doc_title=title)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()

    usable_width = pdf.w - pdf.l_margin - pdf.r_margin

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue
        if line in ("---", "***", "___"):
            pdf.ln(2)
            pdf.set_draw_color(203, 213, 225)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(4)
            continue

        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(
                usable_width,
                8,
                _pdf_safe_text(_strip_inline_markdown(line[2:])),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(
                usable_width,
                7,
                _pdf_safe_text(_strip_inline_markdown(line[3:])),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(79, 70, 229)
            pdf.multi_cell(
                usable_width,
                6.5,
                _pdf_safe_text(_strip_inline_markdown(line[4:])),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(1)
        elif line.startswith(("- ", "* ")):
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 41, 59)
            bullet_text = _pdf_safe_text(_strip_inline_markdown(line[2:]))
            pdf.multi_cell(
                usable_width,
                5.5,
                f"  * {bullet_text}",
                new_x="LMARGIN",
                new_y="NEXT",
            )
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(
                usable_width,
                5.5,
                _pdf_safe_text(_strip_inline_markdown(line)),
                new_x="LMARGIN",
                new_y="NEXT",
            )

    raw_out = pdf.output()
    return bytes(raw_out)


def markdown_to_docx_bytes(markdown_text: str, *, title: str = "EAAP Executive Report") -> bytes:
    """Render Markdown analysis into a formatted Word (.docx) byte stream."""
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(30, 41, 59)

    header_p = doc.sections[0].header.paragraphs[0]
    header_run = header_p.add_run(f"Enterprise Agentic AI Platform (EAAP) — {title}")
    header_run.font.size = Pt(8.5)
    header_run.font.color.rgb = RGBColor(100, 116, 139)

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line in ("---", "***", "___"):
            continue

        if line.startswith("# "):
            doc.add_heading(_strip_inline_markdown(line[2:]), level=1)
        elif line.startswith("## "):
            doc.add_heading(_strip_inline_markdown(line[3:]), level=2)
        elif line.startswith("### "):
            heading = doc.add_heading(_strip_inline_markdown(line[4:]), level=3)
            for run in heading.runs:
                run.font.color.rgb = RGBColor(79, 70, 229)
        elif line.startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(p, line[2:].strip())
        elif re.match(r"^\d+\.\s+", line):
            item_text = re.sub(r"^\d+\.\s+", "", line)
            p = doc.add_paragraph(style="List Number")
            _add_formatted_runs(p, item_text)
        else:
            p = doc.add_paragraph()
            _add_formatted_runs(p, line)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
