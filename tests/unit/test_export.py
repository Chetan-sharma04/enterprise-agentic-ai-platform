"""Unit tests for PDF and Word (.docx) executive report exporters."""

from __future__ import annotations

import io

from docx import Document

from eaap.core.export import markdown_to_docx_bytes, markdown_to_pdf_bytes

SAMPLE_MARKDOWN = """# Enterprise Agentic AI Platform — Executive Report

**Execution ID:** `exec-123`  
**Cost Baseline:** ₹0 local-first — zero cloud spend

### Executive Summary
Evaluating **RAG** in manufacturing cut lookup time from 18.0 minutes to 2.5 minutes.

### Advantages
- **Faster SOP search** with `document_search`
- Standardized compliance across shifts

### Recommendations
1. Run pilot on 1–2 maintenance lines.
2. Keep human approval gates enabled.
"""


def test_markdown_to_pdf_bytes_valid_pdf_and_unicode_safe() -> None:
    pdf_bytes = markdown_to_pdf_bytes(SAMPLE_MARKDOWN, title="Manufacturing RAG Report — Test")
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 800


def test_markdown_to_docx_bytes_valid_word_document() -> None:
    docx_bytes = markdown_to_docx_bytes(SAMPLE_MARKDOWN, title="Manufacturing RAG Report")
    assert docx_bytes.startswith(b"PK")
    doc = Document(io.BytesIO(docx_bytes))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Executive Summary" in full_text
    assert "Faster SOP search" in full_text
