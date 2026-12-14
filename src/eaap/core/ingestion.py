"""Document ingestion and text extraction for PDF, Word, Markdown, text, CSV, and JSON."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_KNOWLEDGE_EXTENSIONS: set[str] = {
    ".pdf",
    ".docx",
    ".doc",
    ".md",
    ".markdown",
    ".txt",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".rst",
    ".log",
}


def _decode_text_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_pdf(raw_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {idx}\n{text}")
    return "\n\n".join(pages)


def _extract_docx(raw_bytes: bytes) -> str:
    doc = Document(io.BytesIO(raw_bytes))
    blocks: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading 1" in style_name:
            blocks.append(f"# {text}")
        elif "heading 2" in style_name:
            blocks.append(f"## {text}")
        elif "heading 3" in style_name:
            blocks.append(f"### {text}")
        else:
            blocks.append(text)

    for table in doc.tables:
        rows: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            blocks.append("## Table\n" + "\n".join(rows))

    return "\n\n".join(blocks)


def _extract_legacy_doc(raw_bytes: bytes) -> str:
    """Best-effort pure-Python extraction for `.doc` (ZIP-DOCX, HTML/RTF/text, or binary)."""
    if raw_bytes[:2] == b"PK":
        return _extract_docx(raw_bytes)

    # Plain text / HTML / XML saved with .doc extension
    printable_sample = raw_bytes[:512]
    if b"\x00" not in printable_sample:
        text = _decode_text_bytes(raw_bytes)
        if "<html" in text.lower() or "<body" in text.lower():
            stripped = re.sub(r"<[^>]+>", " ", text)
            return re.sub(r"\s+", " ", stripped).strip()
        if (
            sum(ch.isprintable() or ch in "\n\r\t" for ch in text[:1000]) / max(1, len(text[:1000]))
            > 0.85
        ):
            return text.strip()

    # Legacy Word 97-2003 binary: extract UTF-16LE and ASCII text runs
    utf16_runs = re.findall(rb"(?:[\x20-\x7e]\x00){5,}", raw_bytes)
    decoded_utf16 = [run.decode("utf-16-le", errors="ignore").strip() for run in utf16_runs]
    ascii_runs = re.findall(rb"[\x20-\x7e\r\n]{12,}", raw_bytes)
    decoded_ascii = [
        run.decode("latin-1", errors="ignore").strip()
        for run in ascii_runs
        if not run.startswith((b"Root Entry", b"WordDocument", b"Microsoft"))
    ]
    combined = "\n".join(dict.fromkeys([*decoded_utf16, *decoded_ascii]))
    return combined.strip()


def _extract_delimited(raw_bytes: bytes, delimiter: str = ",") -> str:
    text = _decode_text_bytes(raw_bytes)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    lines = [" | ".join(col.strip() for col in row) for row in reader if any(row)]
    return "\n".join(lines)


def _extract_json(raw_bytes: bytes) -> str:
    text = _decode_text_bytes(raw_bytes)
    try:
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2)
    except Exception:
        return text


def extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract searchable plain text / Markdown from any supported uploaded document."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_KNOWLEDGE_EXTENSIONS:
        supported = sorted(SUPPORTED_KNOWLEDGE_EXTENSIONS)
        raise ValueError(f"Unsupported file format '{suffix}'. Supported: {supported}")

    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    if suffix == ".pdf":
        extracted = _extract_pdf(raw_bytes)
    elif suffix == ".docx":
        extracted = _extract_docx(raw_bytes)
    elif suffix == ".doc":
        extracted = _extract_legacy_doc(raw_bytes)
    elif suffix == ".csv":
        extracted = _extract_delimited(raw_bytes, delimiter=",")
    elif suffix == ".tsv":
        extracted = _extract_delimited(raw_bytes, delimiter="\t")
    elif suffix == ".json":
        extracted = _extract_json(raw_bytes)
    else:
        extracted = _decode_text_bytes(raw_bytes)

    cleaned = extracted.strip()
    if not cleaned:
        raise ValueError(
            f"No readable text could be extracted from '{filename}'. "
            "If this is a scanned image-only PDF or legacy binary .doc, export it as "
            "searchable .pdf, .docx, .md, or .txt."
        )
    return cleaned
