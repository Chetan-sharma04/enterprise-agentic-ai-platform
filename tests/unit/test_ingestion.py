"""Unit tests for multi-format document ingestion (PDF, DOCX, DOC, CSV, JSON, MD/TXT)."""

from __future__ import annotations

import pytest

from eaap.core.export import markdown_to_docx_bytes, markdown_to_pdf_bytes
from eaap.core.ingestion import extract_document_text


def test_extract_pdf_and_docx_roundtrip() -> None:
    src_md = (
        "# Chetan Resume\n\n"
        "## Experience\n"
        "Principal AI Architect specializing in LangGraph, FastAPI, and Azure OpenAI.\n"
    )
    pdf_bytes = markdown_to_pdf_bytes(src_md, title="Chetan Resume")
    pdf_text = extract_document_text("chetan_resume.pdf", pdf_bytes)
    assert "LangGraph" in pdf_text
    assert "Page 1" in pdf_text

    docx_bytes = markdown_to_docx_bytes(src_md, title="Chetan Resume")
    docx_text = extract_document_text("chetan_resume.docx", docx_bytes)
    assert "Principal AI Architect" in docx_text
    assert "LangGraph" in docx_text


def test_extract_doc_csv_json_and_errors() -> None:
    # Plain/HTML .doc and ZIP-DOCX .doc
    html_doc = b"<html><body><h1>Portfolio</h1><p>Sherlook AI 2.0 on Azure</p></body></html>"
    assert "Sherlook AI 2.0" in extract_document_text("portfolio.doc", html_doc)

    docx_bytes = markdown_to_docx_bytes("# Word Doc\nBuilt BeetleBot RAG.", title="Doc")
    assert "BeetleBot" in extract_document_text("legacy_wrap.doc", docx_bytes)

    csv_bytes = b"project,cloud,stack\nSherlook,Azure,FastAPI+AI Search\n"
    assert "Sherlook | Azure | FastAPI+AI Search" in extract_document_text(
        "projects.csv", csv_bytes
    )

    json_bytes = b'{"candidate": "Chetan", "skills": ["LangGraph", "FastAPI"]}'
    assert "Chetan" in extract_document_text("profile.json", json_bytes)

    with pytest.raises(ValueError, match="Unsupported"):
        extract_document_text("malware.sh", b"echo 1")

    with pytest.raises(ValueError, match="empty"):
        extract_document_text("empty.txt", b"")
