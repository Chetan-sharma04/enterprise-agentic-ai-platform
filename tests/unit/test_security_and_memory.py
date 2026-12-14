"""Unit tests for security sanitization, evaluation scoring, and SQLite memory store."""

from __future__ import annotations

import pytest

from eaap.core.evaluation import evaluate_workflow_state
from eaap.core.security import SecurityViolationError, sanitize_error, validate_user_query
from eaap.memory.conversation import SQLiteMemoryStore


def test_query_validation_and_error_sanitization() -> None:
    assert validate_user_query("  Analyze RAG ROI  ") == "Analyze RAG ROI"
    with pytest.raises(SecurityViolationError):
        validate_user_query("ab")
    with pytest.raises(SecurityViolationError):
        validate_user_query("bad\x00query")

    sanitized = sanitize_error(
        "Failure at /Users/chetan/secret/file with key sk-abcdef1234567890",
        extra_secrets=["my-private-secret"],
    )
    assert "/Users/chetan" not in sanitized
    assert "sk-abcdef1234567890" not in sanitized


def test_sqlite_memory_store_roundtrip() -> None:
    store = SQLiteMemoryStore(":memory:")
    assert store.ping() is True

    store.add_message("conv-1", "user", "Analyze manufacturing RAG", execution_id="exec-1")
    store.add_message(
        "conv-1", "assistant", "Here is the structured analysis", execution_id="exec-1"
    )
    msgs = store.get_recent_messages("conv-1")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"

    store.record_audit_event("exec-1", "tool_invoked", "researcher", {"tool": "document_search"})
    events = store.get_audit_events("exec-1")
    assert len(events) == 1
    assert events[0]["event_type"] == "tool_invoked"

    store.add_long_term_memory("manufacturing rag", "RAG reduces SOP search time.", "exec-1")
    memories = store.search_long_term_memory("manufacturing")
    assert len(memories) == 1
    store.close()


def test_evaluation_scoring_detects_policy_violation() -> None:
    bad_state = {
        "plan": [{"step": 1}],
        "research_results": [],
        "analysis": "short",
        "approval_required": True,
        "approval_status": "pending",
        "execution_result": {"executed": True},
        "errors": [],
    }
    res = evaluate_workflow_state(bad_state)
    assert res["policy_compliance"] == 0.0
    assert res["passed"] is False
