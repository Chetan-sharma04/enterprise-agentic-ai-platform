"""Shared typed state passed across LangGraph orchestration nodes."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Typed shared state dictionary for the EAAP multi-agent workflow."""

    request_id: str
    execution_id: str
    conversation_id: str
    user_query: str
    provider: str
    model: str
    require_approval: bool
    conversation_context: list[dict[str, Any]]

    plan: list[dict[str, Any]]
    proposed_filename: str
    research_results: list[dict[str, Any]]
    analysis: str
    proposed_action: dict[str, Any]
    execution_result: dict[str, Any]

    approval_required: bool
    approval_status: str
    approval_reason: str

    final_response: str
    timeline: list[dict[str, Any]]
    errors: list[str]
    retry_count: int
    max_retries: int
    review_passed: bool
    review_feedback: str
    evaluation: dict[str, Any]
    token_usage: dict[str, int]
    status: str
