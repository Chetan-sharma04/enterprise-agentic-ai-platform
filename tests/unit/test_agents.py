"""Unit tests for all five specialist agents."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from eaap.agents.analyst import AnalystAgent
from eaap.agents.executor import ExecutorAgent
from eaap.agents.planner import PlannerAgent
from eaap.agents.researcher import ResearcherAgent
from eaap.agents.reviewer import ReviewerAgent
from eaap.core.config import Settings
from eaap.llm.factory import LLMProviderFactory
from eaap.tools.enterprise import build_default_tool_registry

SAMPLE_QUERY = (
    "Analyze the advantages and disadvantages of implementing an enterprise RAG system "
    "for a manufacturing company."
)


def _setup_settings(tmp_path: Path) -> Settings:
    kb_dir = tmp_path / "kb"
    src_kb = Path(__file__).resolve().parents[2] / "data" / "knowledge_base"
    shutil.copytree(src_kb, kb_dir)
    return Settings(
        knowledge_base_dir=kb_dir,
        workspace_output_dir=tmp_path / "outputs",
        database_url="sqlite:///:memory:",
    )


@pytest.mark.anyio
async def test_specialist_agents_pipeline_step_by_step(tmp_path: Path) -> None:
    settings = _setup_settings(tmp_path)
    llm = LLMProviderFactory.create("mock", settings=settings)
    registry = build_default_tool_registry(settings)

    state: dict = {
        "request_id": "req-1",
        "execution_id": "exec-1",
        "conversation_id": "conv-1",
        "user_query": SAMPLE_QUERY,
        "provider": "mock",
        "model": llm.model_name,
        "require_approval": True,
        "conversation_context": [],
        "timeline": [],
        "errors": [],
        "retry_count": 0,
        "max_retries": 2,
    }

    planner = PlannerAgent(llm, registry.list_names())
    state.update(await planner.run(state))
    assert len(state["plan"]) == 4
    assert state["approval_required"] is True

    researcher = ResearcherAgent(llm, registry)
    state.update(await researcher.run(state))
    assert len(state["research_results"]) >= 3

    analyst = AnalystAgent(llm, registry)
    state.update(await analyst.run(state))
    assert "Advantages" in state["analysis"]
    assert state["proposed_action"]["tool"] == "save_report"

    # Executor refuses unapproved write
    executor = ExecutorAgent(llm, registry)
    blocked_update = await executor.run(state)
    assert blocked_update["execution_result"]["executed"] is False

    # Executor succeeds once approved
    state["approval_status"] = "approved"
    state.update(await executor.run(state))
    assert state["execution_result"]["executed"] is True

    reviewer = ReviewerAgent(llm)
    state.update(await reviewer.run(state))
    assert state["review_passed"] is True
    assert state["evaluation"]["overall_score"] >= 0.7
