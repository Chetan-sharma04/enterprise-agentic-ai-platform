"""Integration tests for LangGraph orchestration, SQLite checkpointing, retries, and errors."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from eaap.core.config import Settings
from eaap.graph.workflow import EAAPOrchestrator
from eaap.llm.base import BaseLLMProvider, LLMMessage, LLMResponse
from eaap.llm.mock_provider import MockLLMProvider
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.models.requests import AgentRunRequest, ApprovalDecisionRequest
from eaap.tools.enterprise import build_default_tool_registry

ACCEPTANCE_QUERY = (
    "Analyze the advantages and disadvantages of implementing an enterprise RAG system "
    "for a manufacturing company."
)


def _make_test_settings(tmp_path: Path) -> Settings:
    kb_dir = tmp_path / "kb"
    src_kb = Path(__file__).resolve().parents[2] / "data" / "knowledge_base"
    shutil.copytree(src_kb, kb_dir)
    return Settings(
        llm_provider="mock",
        database_url=f"sqlite:///{tmp_path / 'eaap_test.db'}",
        knowledge_base_dir=kb_dir,
        workspace_output_dir=tmp_path / "outputs",
        max_retries=1,
    )


@pytest.mark.anyio
async def test_hitl_pause_persist_across_restart_and_approve(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    store1 = SQLiteMemoryStore(settings.sqlite_db_path)
    registry1 = build_default_tool_registry(settings, store1)
    orch1 = EAAPOrchestrator(settings=settings, store=store1, registry=registry1)

    paused = await orch1.run(
        AgentRunRequest(query=ACCEPTANCE_QUERY, provider="mock", require_approval=True)
    )
    assert paused.status == "awaiting_approval"
    assert paused.approval_status == "pending"
    assert paused.proposed_action.get("tool") == "save_report"
    assert list((tmp_path / "outputs").glob("*.md")) == []
    store1.close()

    # Simulate process restart: new store & orchestrator against same SQLite DB
    store2 = SQLiteMemoryStore(settings.sqlite_db_path)
    registry2 = build_default_tool_registry(settings, store2)
    orch2 = EAAPOrchestrator(settings=settings, store=store2, registry=registry2)

    completed = await orch2.decide_approval(
        paused.execution_id,
        approved=True,
        decision=ApprovalDecisionRequest(reviewer="chetan", reason="Looks solid"),
    )
    assert completed.status == "completed"
    assert completed.approval_status == "approved"
    assert completed.execution_result.get("executed") is True
    assert len(list((tmp_path / "outputs").glob("*.md"))) == 1
    assert completed.evaluation.get("passed") is True
    assert completed.total_tokens.total_tokens > 0
    store2.close()


@pytest.mark.anyio
async def test_hitl_reject_skips_executor_and_preserves_analysis(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    store = SQLiteMemoryStore(settings.sqlite_db_path)
    registry = build_default_tool_registry(settings, store)
    orch = EAAPOrchestrator(settings=settings, store=store, registry=registry)

    paused = await orch.run(
        AgentRunRequest(query=ACCEPTANCE_QUERY, provider="mock", require_approval=True)
    )
    rejected = await orch.decide_approval(
        paused.execution_id,
        approved=False,
        decision=ApprovalDecisionRequest(reviewer="auditor", reason="Hold report write"),
    )
    assert rejected.status == "rejected"
    assert rejected.approval_status == "rejected"
    assert rejected.execution_result.get("executed") is False
    assert list((tmp_path / "outputs").glob("*.md")) == []
    assert "Advantages" in rejected.final_response
    assert "Rejected by human reviewer" in rejected.final_response
    store.close()


class RetryThenPassLLM(BaseLLMProvider):
    """Test LLM that fails reviewer validation once before succeeding on retry."""

    provider_name = "mock"
    model_name = "retry-test"

    def __init__(self) -> None:
        self._delegate = MockLLMProvider()
        self._review_calls = 0

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        system_text = "\n".join(m.content for m in messages if m.role == "system")
        if "[ROLE:REVIEWER]" in system_text:
            self._review_calls += 1
            if self._review_calls == 1:
                return LLMResponse(
                    content=json.dumps({"passed": False, "feedback": "Need deeper check."}),
                    provider="mock",
                    model=self.model_name,
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                )
        return await self._delegate.generate(
            messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )


@pytest.mark.anyio
async def test_reviewer_triggers_planner_retry_on_first_failure(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    store = SQLiteMemoryStore(settings.sqlite_db_path)
    registry = build_default_tool_registry(settings, store)
    orch = EAAPOrchestrator(
        settings=settings, store=store, registry=registry, llm_override=RetryThenPassLLM()
    )

    result = await orch.run(AgentRunRequest(query=ACCEPTANCE_QUERY, require_approval=False))
    assert result.status == "completed"
    planner_steps = [s for s in result.timeline if s.agent == "planner"]
    assert len(planner_steps) == 2
    store.close()


class FailingLLM(BaseLLMProvider):
    provider_name = "mock"
    model_name = "failing-test"

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        raise RuntimeError("Simulated upstream outage with secret sk-1234567890abcdef")


@pytest.mark.anyio
async def test_error_handler_sanitizes_and_recovers_gracefully(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    store = SQLiteMemoryStore(settings.sqlite_db_path)
    registry = build_default_tool_registry(settings, store)
    orch = EAAPOrchestrator(
        settings=settings, store=store, registry=registry, llm_override=FailingLLM()
    )

    result = await orch.run(AgentRunRequest(query=ACCEPTANCE_QUERY, require_approval=False))
    assert result.status == "failed"
    assert result.errors
    assert "sk-1234567890abcdef" not in result.final_response
    assert any(s.agent == "error_handler" for s in result.timeline)
    store.close()
