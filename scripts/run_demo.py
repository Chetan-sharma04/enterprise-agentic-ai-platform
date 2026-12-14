"""End-to-end local CLI demo verifying the Week 1 acceptance criteria."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from eaap.core.config import Settings
from eaap.core.logging import configure_logging
from eaap.graph.workflow import EAAPOrchestrator
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.models.requests import AgentRunRequest, ApprovalDecisionRequest
from eaap.tools.enterprise import build_default_tool_registry

DEMO_QUERY = (
    "Analyze the advantages and disadvantages of implementing an enterprise RAG system "
    "for a manufacturing company."
)


async def main() -> int:
    settings = Settings.from_env()
    settings.ensure_local_directories()
    configure_logging(settings.log_level)

    store = SQLiteMemoryStore(settings.sqlite_db_path)
    registry = build_default_tool_registry(settings, store)
    orchestrator = EAAPOrchestrator(settings=settings, store=store, registry=registry)

    print(f"\n[1/3] Submitting Week 1 acceptance query with provider='{settings.llm_provider}'...")
    initial = await orchestrator.run(
        AgentRunRequest(query=DEMO_QUERY, provider=settings.llm_provider, require_approval=True)
    )
    print(
        f" -> execution_id={initial.execution_id}, status={initial.status}, "
        f"approval_status={initial.approval_status}"
    )

    if initial.status == "awaiting_approval":
        print(
            f"\n[2/3] Workflow paused at HITL Approval Gate for tool: "
            f"{initial.proposed_action.get('tool')}"
        )
        print(" -> Approving action as 'demo-reviewer'...")
        final = await orchestrator.decide_approval(
            initial.execution_id,
            approved=True,
            decision=ApprovalDecisionRequest(
                reviewer="demo-reviewer",
                reason="Approved for executive manufacturing RAG report generation.",
            ),
        )
    else:
        final = initial

    print(
        f"\n[3/3] Completed! status={final.status}, "
        f"score={final.evaluation.get('overall_score')}, "
        f"duration_ms={final.total_duration_ms:.1f}"
    )
    print("\nExecution Timeline:")
    for step in final.timeline:
        print(
            f"  - {step.agent:<14} | {step.status:<16} | "
            f"{step.duration_ms:>7.2f} ms | {step.summary}"
        )

    report_path = (final.execution_result.get("output") or {}).get("relative_path")
    if report_path:
        print(f"\nSaved authorized report: {Path(report_path)}")
    print("\nEvaluation Summary:")
    print(json.dumps(final.evaluation, indent=2))
    store.close()
    return 0 if final.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
