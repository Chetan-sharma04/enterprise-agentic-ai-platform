"""Multi-agent workflow, HITL approval, conversation history, and tool discovery endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status

from eaap.api.dependencies import get_memory_store, get_orchestrator, get_tool_registry
from eaap.core.security import sanitize_error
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
