"""Multi-agent workflow, HITL approval, conversation history, and tool discovery endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from eaap.api.dependencies import (
    get_app_settings,
    get_memory_store,
    get_orchestrator,
    get_tool_registry,
)
from eaap.core.config import Settings
from eaap.core.export import markdown_to_docx_bytes, markdown_to_pdf_bytes
from eaap.core.ingestion import SUPPORTED_KNOWLEDGE_EXTENSIONS, extract_document_text
from eaap.core.security import SecurityViolationError, resolve_safe_output_path, sanitize_error
from eaap.graph.workflow import (
    EAAPOrchestrator,
    ExecutionNotFoundError,
    InvalidApprovalStateError,
)
from eaap.llm.base import LLMConfigurationError, LLMProviderError
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.models.requests import (
    AgentRunRequest,
    AgentRunResponse,
    ApprovalDecisionRequest,
    ConversationHistoryResponse,
    ConversationMessageRecord,
    ExecutionSummary,
    ToolDescriptor,
)
from eaap.tools.registry import ToolRegistry

router = APIRouter(prefix="/api/v1", tags=["agents"])


@router.post("/agent/run", response_model=AgentRunResponse)
async def run_agent_workflow(
    payload: AgentRunRequest,
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> AgentRunResponse:
    """Start a LangGraph multi-agent execution, pausing at approval_gate if required."""
    try:
        return await orchestrator.run(payload)
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_error(exc),
        ) from exc
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=sanitize_error(exc),
        ) from exc


def _sse_stream(events: AsyncIterator[dict[str, object]]) -> StreamingResponse:
    async def _gen() -> AsyncIterator[str]:
        async for event in events:
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/agent/run/stream")
async def run_agent_workflow_stream(
    payload: AgentRunRequest,
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> StreamingResponse:
    """Stream per-agent orchestration updates as Server-Sent Events (SSE)."""
    return _sse_stream(orchestrator.run_stream(payload))


@router.get("/agent/{execution_id}", response_model=AgentRunResponse)
def get_agent_execution(
    execution_id: str,
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> AgentRunResponse:
    """Retrieve status, timeline, evaluation, and audit trail for a workflow execution."""
    try:
        return orchestrator.get_execution(execution_id)
    except ExecutionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post("/agent/{execution_id}/approve", response_model=AgentRunResponse)
async def approve_agent_execution(
    execution_id: str,
    payload: ApprovalDecisionRequest = Body(default_factory=ApprovalDecisionRequest),
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> AgentRunResponse:
    """Approve a paused workflow action and resume LangGraph execution from checkpoint."""
    try:
        return await orchestrator.decide_approval(execution_id, approved=True, decision=payload)
    except ExecutionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidApprovalStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/agent/{execution_id}/reject", response_model=AgentRunResponse)
async def reject_agent_execution(
    execution_id: str,
    payload: ApprovalDecisionRequest = Body(default_factory=ApprovalDecisionRequest),
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> AgentRunResponse:
    """Reject a paused sensitive action and safely conclude the workflow."""
    try:
        return await orchestrator.decide_approval(execution_id, approved=False, decision=payload)
    except ExecutionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidApprovalStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/agent/{execution_id}/approve/stream")
async def approve_agent_execution_stream(
    execution_id: str,
    payload: ApprovalDecisionRequest = Body(default_factory=ApprovalDecisionRequest),
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> StreamingResponse:
    """Stream HITL approval resume stages (Executor -> Reviewer -> Finalizer) via SSE."""
    return _sse_stream(
        orchestrator.decide_approval_stream(execution_id, approved=True, decision=payload)
    )


@router.post("/agent/{execution_id}/reject/stream")
async def reject_agent_execution_stream(
    execution_id: str,
    payload: ApprovalDecisionRequest = Body(default_factory=ApprovalDecisionRequest),
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> StreamingResponse:
    """Stream HITL rejection resume stages via SSE."""
    return _sse_stream(
        orchestrator.decide_approval_stream(execution_id, approved=False, decision=payload)
    )


@router.get("/agent/{execution_id}/export")
def export_agent_report(
    execution_id: str,
    format: Literal["pdf", "docx", "md"] = Query(default="pdf"),
    orchestrator: EAAPOrchestrator = Depends(get_orchestrator),
) -> Response:
    """Export the generated execution report as PDF, Word (.docx), or Markdown."""
    try:
        execution = orchestrator.get_execution(execution_id)
    except ExecutionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    proposed_args = (execution.proposed_action or {}).get("arguments") or {}
    content = str(
        proposed_args.get("content") or execution.final_response or execution.analysis or ""
    ).strip()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No report content available to export for this execution.",
        )

    raw_name = str(proposed_args.get("filename") or f"{execution_id}-report.md")
    stem = Path(raw_name).stem or execution_id
    title = execution.user_query[:80]

    if format == "pdf":
        data = markdown_to_pdf_bytes(content, title=title)
        media_type = "application/pdf"
    elif format == "docx":
        data = markdown_to_docx_bytes(content, title=title)
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        data = content.encode("utf-8")
        media_type = "text/markdown; charset=utf-8"

    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{stem}.{format}"'},
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationHistoryResponse)
def get_conversation_history(
    conversation_id: str,
    store: SQLiteMemoryStore = Depends(get_memory_store),
) -> ConversationHistoryResponse:
    """Retrieve persisted conversation turns and linked execution summaries."""
    raw_messages = store.get_recent_messages(conversation_id, limit=50)
    raw_executions = store.list_executions(conversation_id=conversation_id, limit=25)
    return ConversationHistoryResponse(
        conversation_id=conversation_id,
        messages=[ConversationMessageRecord.model_validate(m) for m in raw_messages],
        executions=[ExecutionSummary.model_validate(e) for e in raw_executions],
    )


@router.get("/executions", response_model=list[ExecutionSummary])
def list_recent_executions(
    limit: int = Query(default=20, ge=1, le=100),
    store: SQLiteMemoryStore = Depends(get_memory_store),
) -> list[ExecutionSummary]:
    """List recent workflow executions across conversations."""
    return [ExecutionSummary.model_validate(e) for e in store.list_executions(limit=limit)]


@router.get("/tools", response_model=list[ToolDescriptor])
def list_registered_tools(
    registry: ToolRegistry = Depends(get_tool_registry),
) -> list[ToolDescriptor]:
    """Inspect allowlisted tools and their JSON/MCP schemas."""
    return registry.list_descriptors()


@router.get("/knowledge")
def list_knowledge_documents(
    settings: Settings = Depends(get_app_settings),
) -> list[dict[str, object]]:
    """List built-in and local user-uploaded knowledge files available to Researcher."""
    docs: list[dict[str, object]] = []
    sources = [
        ("built-in", settings.knowledge_base_dir),
        ("uploaded (local only)", settings.uploads_dir),
    ]
    for source_type, directory in sources:
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_KNOWLEDGE_EXTENSIONS:
                docs.append(
                    {
                        "filename": path.name,
                        "extension": path.suffix.lower(),
                        "size_bytes": path.stat().st_size,
                        "source_type": source_type,
                    }
                )
    return docs


@router.post("/knowledge/upload")
async def upload_knowledge_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, object]:
    """Safely store an uploaded document in the gitignored local `uploads_dir`."""
    raw_name = file.filename or ""
    try:
        target = resolve_safe_output_path(
            settings.uploads_dir,
            raw_name,
            allowed_extensions=SUPPORTED_KNOWLEDGE_EXTENSIONS,
        )
    except SecurityViolationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(payload) > 5_000_000:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds 5 MB limit.",
        )
    try:
        extracted_text = extract_document_text(target.name, payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    target.write_bytes(payload)
    return {
        "uploaded": True,
        "filename": target.name,
        "extension": target.suffix.lower(),
        "size_bytes": len(payload),
        "extracted_chars": len(extracted_text),
        "storage": "local_uploads",
    }
