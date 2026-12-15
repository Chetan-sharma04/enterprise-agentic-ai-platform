"""Built-in enterprise tools and default registry builder (Layer 5)."""

from __future__ import annotations

import json
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from eaap.core.config import Settings
from eaap.core.ingestion import SUPPORTED_KNOWLEDGE_EXTENSIONS, extract_document_text
from eaap.core.security import PermissionLevel, resolve_safe_output_path
from eaap.tools.calculator import CalculatorInput, CalculatorOutput, safe_calculate
from eaap.tools.interfaces import BaseDocumentRetriever, DocumentChunk
from eaap.tools.registry import ToolDefinition, ToolRegistry

if TYPE_CHECKING:
    from eaap.memory.conversation import SQLiteMemoryStore


# ---------------------------------------------------------------------------
# 1. Date / Time Utility
# ---------------------------------------------------------------------------


class DateTimeInput(BaseModel):
    operation: str = Field(
        default="now",
        description="Supported operations: 'now' or 'days_between'.",
    )
    start_date: str | None = Field(default=None, description="ISO date string (YYYY-MM-DD).")
    end_date: str | None = Field(default=None, description="ISO date string (YYYY-MM-DD).")


class DateTimeOutput(BaseModel):
    iso_utc: str
    date_utc: str
    weekday: str
    days_difference: int | None = None


def _run_datetime_utility(payload: DateTimeInput) -> DateTimeOutput:
    now = datetime.now(UTC)
    days_diff: int | None = None
    if payload.operation == "days_between" and payload.start_date and payload.end_date:
        start_dt = datetime.fromisoformat(payload.start_date)
        end_dt = datetime.fromisoformat(payload.end_date)
        days_diff = (end_dt - start_dt).days
    return DateTimeOutput(
        iso_utc=now.isoformat(),
        date_utc=now.date().isoformat(),
        weekday=now.strftime("%A"),
        days_difference=days_diff,
    )


# ---------------------------------------------------------------------------
# 2. Local Document Search (RAG-interface compatible)
# ---------------------------------------------------------------------------


class DocumentSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    top_k: int = Field(default=5, ge=1, le=12)


class DocumentSearchOutput(BaseModel):
    query: str
    matches: list[dict[str, Any]]
    total_matches: int


class LocalDocumentRetriever(BaseDocumentRetriever):
    """Keyword-scored multi-format retriever implementing `BaseDocumentRetriever`."""

    def __init__(self, knowledge_dir: Path, uploads_dir: Path | None = None) -> None:
        self.knowledge_dir = knowledge_dir
        self.uploads_dir = uploads_dir

    def search(self, query: str, top_k: int = 5) -> list[DocumentChunk]:
        search_dirs = [d for d in (self.knowledge_dir, self.uploads_dir) if d and d.exists()]
        if not search_dirs:
            return []
        tokens = [t for t in re.findall(r"[a-z0-9]{3,}", query.lower())]
        chunks: list[DocumentChunk] = []
        fallback_chunks: list[tuple[float, DocumentChunk]] = []

        doc_paths: list[Path] = []
        for directory in search_dirs:
            doc_paths.extend(
                sorted(
                    p
                    for p in directory.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in SUPPORTED_KNOWLEDGE_EXTENSIONS
                    and p.name != "kb_records.json"
                )
            )
        for path in doc_paths:
            try:
                text = extract_document_text(path.name, path.read_bytes())
            except Exception:
                continue
            sections = [sec.strip() for sec in text.split("\n## ") if sec.strip()]
            if len(sections) == 1 and len(sections[0]) > 1400:
                raw_text = sections[0]
                sections = [raw_text[i : i + 1200] for i in range(0, len(raw_text), 1200)]

            fname_lower = path.stem.lower()
            mtime = path.stat().st_mtime

            for idx, section in enumerate(sections):
                lowered = section.lower()
                hits = sum(lowered.count(tok) for tok in tokens) if tokens else 1
                fname_bonus = sum(3 for tok in tokens if tok in fname_lower)
                total_score = float(hits + fname_bonus)
                first_line = section.splitlines()[0].lstrip("# ").strip()
                chunk = DocumentChunk(
                    document_id=f"{path.stem}#sec-{idx}",
                    title=first_line[:120] or path.name,
                    source=path.name,
                    content=section[:1400],
                    score=total_score,
                    metadata={"file": path.name, "extension": path.suffix.lower()},
                )
                if total_score > 0:
                    chunks.append(chunk)
                elif idx == 0:
                    fallback_chunks.append((mtime, chunk))

        chunks.sort(key=lambda c: c.score, reverse=True)
        if len(chunks) < top_k and fallback_chunks:
            fallback_chunks.sort(key=lambda pair: pair[0], reverse=True)
            seen_sources = {c.source for c in chunks}
            for _, fb in fallback_chunks:
                if fb.source not in seen_sources:
                    chunks.append(fb)
                    seen_sources.add(fb.source)
                if len(chunks) >= top_k:
                    break
        return chunks[:top_k]


# ---------------------------------------------------------------------------
# 3. Knowledge-Base Lookup
# ---------------------------------------------------------------------------


class KnowledgeLookupInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    limit: int = Field(default=4, ge=1, le=10)


class KnowledgeLookupOutput(BaseModel):
    query: str
    records: list[dict[str, Any]]
    long_term_memories: list[dict[str, Any]]


def _run_knowledge_lookup(
    payload: KnowledgeLookupInput,
    knowledge_dir: Path,
    memory_store: SQLiteMemoryStore | None,
) -> KnowledgeLookupOutput:
    kb_file = knowledge_dir / "kb_records.json"
    matched_records: list[dict[str, Any]] = []
    tokens = set(re.findall(r"[a-z0-9]{2,}", payload.query.lower()))

    if kb_file.exists():
        raw_records = json.loads(kb_file.read_text(encoding="utf-8"))
        scored: list[tuple[int, dict[str, Any]]] = []
        for rec in raw_records:
            blob = json.dumps(rec).lower()
            score = sum(1 for tok in tokens if tok in blob)
            if score > 0 or not tokens:
                scored.append((score, rec))
        scored.sort(key=lambda item: item[0], reverse=True)
        matched_records = [item[1] for item in scored[: payload.limit]]
        if not matched_records and raw_records:
            matched_records = raw_records[: min(payload.limit, len(raw_records))]

    memories = (
        memory_store.search_long_term_memory(payload.query, limit=3)
        if memory_store is not None
        else []
    )
    return KnowledgeLookupOutput(
        query=payload.query,
        records=matched_records,
        long_term_memories=memories,
    )


# ---------------------------------------------------------------------------
# 4. Structured Data Analysis
# ---------------------------------------------------------------------------


class DataAnalysisInput(BaseModel):
    values: list[float] = Field(..., min_length=1, max_length=500)
    baseline_value: float | None = Field(default=None)
    target_value: float | None = Field(default=None)
    label: str = Field(default="metric")


class DataAnalysisOutput(BaseModel):
    label: str
    count: int
    total: float
    mean: float
    minimum: float
    maximum: float
    pct_change_baseline_to_target: float | None = None


def _run_data_analysis(payload: DataAnalysisInput) -> DataAnalysisOutput:
    vals = [float(v) for v in payload.values]
    pct_change: float | None = None
    if (
        payload.baseline_value is not None
        and payload.target_value is not None
        and payload.baseline_value != 0
    ):
        pct_change = round(
            ((payload.target_value - payload.baseline_value) / abs(payload.baseline_value)) * 100.0,
            2,
        )
    return DataAnalysisOutput(
        label=payload.label,
        count=len(vals),
        total=round(sum(vals), 4),
        mean=round(statistics.mean(vals), 4),
        minimum=round(min(vals), 4),
        maximum=round(max(vals), 4),
        pct_change_baseline_to_target=pct_change,
    )


# ---------------------------------------------------------------------------
# 5. Task Status Lookup
# ---------------------------------------------------------------------------


class TaskStatusInput(BaseModel):
    execution_id: str | None = Field(default=None)
    limit: int = Field(default=5, ge=1, le=20)


class TaskStatusOutput(BaseModel):
    tasks: list[dict[str, Any]]
    count: int


def _run_task_status(
    payload: TaskStatusInput,
    memory_store: SQLiteMemoryStore | None,
) -> TaskStatusOutput:
    if memory_store is None:
        return TaskStatusOutput(tasks=[], count=0)
    if payload.execution_id:
        record = memory_store.get_execution(payload.execution_id)
        tasks = (
            [
                {
                    "execution_id": record["execution_id"],
                    "status": record["status"],
                    "approval_status": record.get("approval_status"),
                    "provider": record.get("provider"),
                    "updated_at": record.get("updated_at"),
                }
            ]
            if record
            else []
        )
        return TaskStatusOutput(tasks=tasks, count=len(tasks))
    recent = memory_store.list_executions(limit=payload.limit)
    return TaskStatusOutput(tasks=recent, count=len(recent))


# ---------------------------------------------------------------------------
# 6. Authorized Report Writer (Sensitive / HITL Approval Required)
# ---------------------------------------------------------------------------


class SaveReportInput(BaseModel):
    filename: str = Field(..., min_length=3, max_length=120)
    content: str = Field(..., min_length=10, max_length=50000)


class SaveReportOutput(BaseModel):
    saved: bool
    filename: str
    relative_path: str
    bytes_written: int


def _run_save_report(payload: SaveReportInput, output_dir: Path) -> SaveReportOutput:
    target = resolve_safe_output_path(output_dir, payload.filename)
    encoded = payload.content.encode("utf-8")
    target.write_bytes(encoded)
    return SaveReportOutput(
        saved=True,
        filename=target.name,
        relative_path=f"{output_dir.name}/{target.name}",
        bytes_written=len(encoded),
    )


# ---------------------------------------------------------------------------
# Default Registry Builder
# ---------------------------------------------------------------------------


def build_default_tool_registry(
    settings: Settings,
    memory_store: SQLiteMemoryStore | None = None,
) -> ToolRegistry:
    """Create and populate the allowlisted Week 1 enterprise tool registry."""
    registry = ToolRegistry(default_timeout_seconds=settings.tool_timeout_seconds)
    retriever = LocalDocumentRetriever(settings.knowledge_base_dir, settings.uploads_dir)

    registry.register(
        ToolDefinition(
            name="calculator",
            description="Safely evaluate arithmetic and ROI expressions using an AST parser.",
            input_schema=CalculatorInput,
            output_schema=CalculatorOutput,
            permission_level=PermissionLevel.COMPUTE,
            requires_approval=False,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=safe_calculate,
        )
    )

    registry.register(
        ToolDefinition(
            name="datetime_utility",
            description="Return current UTC timestamps or compute day intervals between ISO dates.",
            input_schema=DateTimeInput,
            output_schema=DateTimeOutput,
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=_run_datetime_utility,
        )
    )

    registry.register(
        ToolDefinition(
            name="document_search",
            description="Search local enterprise markdown documents with ranked snippet retrieval.",
            input_schema=DocumentSearchInput,
            output_schema=DocumentSearchOutput,
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=lambda inp: DocumentSearchOutput(
                query=inp.query,
                matches=[c.model_dump() for c in retriever.search(inp.query, top_k=inp.top_k)],
                total_matches=len(retriever.search(inp.query, top_k=inp.top_k)),
            ),
        )
    )

    registry.register(
        ToolDefinition(
            name="knowledge_lookup",
            description=(
                "Query structured enterprise KB records and distilled SQLite long-term memories."
            ),
            input_schema=KnowledgeLookupInput,
            output_schema=KnowledgeLookupOutput,
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=lambda inp: _run_knowledge_lookup(
                inp, settings.knowledge_base_dir, memory_store
            ),
        )
    )

    registry.register(
        ToolDefinition(
            name="data_analysis",
            description="Compute summary statistics and baseline-to-target percentage deltas.",
            input_schema=DataAnalysisInput,
            output_schema=DataAnalysisOutput,
            permission_level=PermissionLevel.COMPUTE,
            requires_approval=False,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=_run_data_analysis,
        )
    )

    registry.register(
        ToolDefinition(
            name="task_status",
            description="Inspect workflow execution status records from the local SQLite store.",
            input_schema=TaskStatusInput,
            output_schema=TaskStatusOutput,
            permission_level=PermissionLevel.READ_ONLY,
            requires_approval=False,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=lambda inp: _run_task_status(inp, memory_store),
        )
    )

    registry.register(
        ToolDefinition(
            name="save_report",
            description=(
                "Persist an approved markdown or JSON report inside the sandboxed output dir."
            ),
            input_schema=SaveReportInput,
            output_schema=SaveReportOutput,
            permission_level=PermissionLevel.WRITE_RESTRICTED,
            requires_approval=True,
            timeout_seconds=settings.tool_timeout_seconds,
            handler=lambda inp: _run_save_report(inp, settings.workspace_output_dir),
        )
    )

    return registry
