"""API request, response, timeline, and tool descriptor schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from eaap.core.security import validate_user_query


class TokenUsage(BaseModel):
    """Token consumption summary for an agent step or full workflow."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ExecutionStep(BaseModel):
    """Single agent or control-node event in the execution timeline."""

    step_id: str
    agent: str
    status: Literal[
        "pending",
        "running",
        "completed",
        "waiting_approval",
        "approved",
        "rejected",
        "failed",
        "skipped",
    ]
    started_at: str
    ended_at: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    summary: str
    output: dict[str, Any] | list[Any] | str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class AgentRunRequest(BaseModel):
    """Payload to start a new multi-agent workflow execution."""

    query: str = Field(..., description="Business or engineering question for the platform.")
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation identifier to link multi-turn memory.",
    )
    provider: Literal["mock", "openai", "ollama"] | None = Field(
        default=None,
        description="Optional LLM provider override; defaults to server LLM_PROVIDER.",
    )
    model: str | None = Field(
        default=None,
        description="Optional model override for the chosen provider.",
    )
    require_approval: bool = Field(
        default=True,
        description="Require human-in-the-loop approval before sensitive tool execution.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return validate_user_query(value)


class ApprovalDecisionRequest(BaseModel):
    """Payload for approving or rejecting a paused workflow execution."""

    reviewer: str = Field(default="human-operator", min_length=1, max_length=120)
    reason: str | None = Field(default=None, max_length=500)


class AgentRunResponse(BaseModel):
    """Full structured workflow execution result and observability payload."""

    execution_id: str
    request_id: str
    conversation_id: str
    status: Literal["running", "awaiting_approval", "completed", "rejected", "failed"]
    provider: str
    model: str
    user_query: str
    plan: list[dict[str, Any]] = Field(default_factory=list)
    research_results: list[dict[str, Any]] = Field(default_factory=list)
    analysis: str = ""
    proposed_action: dict[str, Any] = Field(default_factory=dict)
    execution_result: dict[str, Any] = Field(default_factory=dict)
    approval_required: bool = False
    approval_status: Literal["not_required", "pending", "approved", "rejected"] = "not_required"
    approval_reason: str = ""
    final_response: str = ""
    timeline: list[ExecutionStep] = Field(default_factory=list)
    audit_events: list[dict[str, Any]] = Field(default_factory=list)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    total_tokens: TokenUsage = Field(default_factory=TokenUsage)
    total_duration_ms: float = 0.0
    errors: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class ExecutionSummary(BaseModel):
    """Compact execution record for history tables and analytics."""

    execution_id: str
    conversation_id: str
    status: str
    provider: str
    model: str
    user_query: str
    approval_status: str
    total_duration_ms: float = 0.0
    created_at: datetime
    updated_at: datetime


class ConversationMessageRecord(BaseModel):
    """Persisted turn in a conversation."""

    id: int
    conversation_id: str
    execution_id: str | None = None
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: datetime


class ConversationHistoryResponse(BaseModel):
    """Full conversation thread and linked workflow executions."""

    conversation_id: str
    messages: list[ConversationMessageRecord] = Field(default_factory=list)
    executions: list[ExecutionSummary] = Field(default_factory=list)


class ToolDescriptor(BaseModel):
    """MCP-aligned tool definition exposed by the controlled registry."""

    name: str
    description: str
    permission_level: str
    requires_approval: bool
    timeout_seconds: float
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class HealthResponse(BaseModel):
    """Gateway health and subsystem readiness snapshot."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    default_provider: str
    available_providers: list[str]
    database_status: str
    tools_registered: list[str]
    timestamp: datetime
