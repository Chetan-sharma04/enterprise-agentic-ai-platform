"""Conditional routing edges for the EAAP LangGraph workflow."""

from __future__ import annotations

from collections.abc import Callable

from eaap.graph.state import AgentState


def route_on_error_or(next_node: str) -> Callable[[AgentState], str]:
    """Build a conditional router that diverts to `error_handler` when a fatal error occurs."""

    def _router(state: AgentState) -> str:
        if state.get("status") == "failed" and state.get("errors"):
            return "error_handler"
        return next_node

    return _router


def route_after_approval(state: AgentState) -> str:
    """Route to `executor` when approved/not required, or skip to `reviewer` when rejected."""
    if state.get("status") == "failed" and state.get("errors"):
        return "error_handler"
    if state.get("approval_status") == "rejected":
        return "reviewer"
    return "executor"


def route_after_reviewer(state: AgentState) -> str:
    """Route back to `planner` on failed review within retry budget, else `finalizer`."""
    if state.get("status") == "failed" and not state.get("analysis"):
        return "error_handler"
    review_passed = bool(state.get("review_passed", False))
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 2))
    if not review_passed and retry_count <= max_retries:
        return "planner"
    return "finalizer"
