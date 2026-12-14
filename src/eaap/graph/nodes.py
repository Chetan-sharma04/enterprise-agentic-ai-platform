"""LangGraph node wrappers, HITL approval gate, error handler, and finalizer."""

from __future__ import annotations

import time
from typing import Any

from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from eaap.agents.analyst import AnalystAgent
from eaap.agents.base import build_timeline_step, utc_now_iso
from eaap.agents.executor import ExecutorAgent
from eaap.agents.planner import PlannerAgent
from eaap.agents.reviewer import ReviewerAgent
from eaap.core.evaluation import evaluate_workflow_state
from eaap.core.logging import get_logger
from eaap.core.security import sanitize_error
from eaap.graph.state import AgentState
from eaap.llm.base import BaseLLMProvider
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.tools.registry import ToolRegistry

logger = get_logger("graph.nodes")


class GraphNodes:
    """Collection of async LangGraph node callables sharing LLM, tools, and SQLite store."""

    def __init__(
        self,
        *,
        llm: BaseLLMProvider,
        registry: ToolRegistry,
        store: SQLiteMemoryStore,
        secrets_to_redact: tuple[str, ...] = (),
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.store = store
        self.secrets_to_redact = secrets_to_redact

        self.planner = PlannerAgent(llm=llm, available_tools=registry.list_names())
        from eaap.agents.researcher import ResearcherAgent

        self.researcher = ResearcherAgent(llm=llm, registry=registry)
        self.analyst = AnalystAgent(llm=llm, registry=registry)
        self.executor = ExecutorAgent(llm=llm, registry=registry)
        self.reviewer = ReviewerAgent(llm=llm)

    def _handle_node_exception(
        self, agent_name: str, exc: Exception, state: AgentState, started_at: str, t0: float
    ) -> dict[str, Any]:
        safe_msg = sanitize_error(exc, extra_secrets=self.secrets_to_redact)
        logger.error(
            "Agent node failed: %s",
            safe_msg,
            extra={"agent": agent_name, "event": "agent_error"},
        )
        self.store.record_audit_event(
            str(state["execution_id"]),
            "agent_error",
            agent_name,
            {"error": safe_msg},
        )
        timeline = list(state.get("timeline") or [])
        timeline.append(
            build_timeline_step(
                step_id=f"{agent_name}-err",
                agent=agent_name,
                status="failed",
                started_at=started_at,
                duration_ms=(time.perf_counter() - t0) * 1000,
                summary=f"Node failed: {safe_msg}",
                output={"error": safe_msg},
            )
        )
        errors = list(state.get("errors") or [])
        errors.append(f"{agent_name}: {safe_msg}")
        return {"errors": errors, "status": "failed", "timeline": timeline}

    async def planner_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        try:
            update = await self.planner.run(state)
            self.store.record_audit_event(
                str(state["execution_id"]),
                "plan_created",
                "planner",
                {
                    "steps": len(update.get("plan") or []),
                    "approval_required": update.get("approval_required"),
                },
            )
            return update
        except Exception as exc:
            return self._handle_node_exception("planner", exc, state, started_at, t0)

    async def researcher_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        try:
            update = await self.researcher.run(state)
            self.store.record_audit_event(
                str(state["execution_id"]),
                "research_completed",
                "researcher",
                {"evidence_count": len(update.get("research_results") or [])},
            )
            return update
        except Exception as exc:
            return self._handle_node_exception("researcher", exc, state, started_at, t0)

    async def analyst_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        try:
            update = await self.analyst.run(state)
            self.store.record_audit_event(
                str(state["execution_id"]),
                "analysis_completed",
                "analyst",
                {"proposed_tool": (update.get("proposed_action") or {}).get("tool")},
            )
            return update
        except Exception as exc:
            return self._handle_node_exception("analyst", exc, state, started_at, t0)

    async def approval_gate_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        approval_required = bool(state.get("approval_required", True))
        current_status = str(state.get("approval_status") or "pending")
        timeline = list(state.get("timeline") or [])

        if not approval_required:
            timeline.append(
                build_timeline_step(
                    step_id="approval-gate",
                    agent="approval_gate",
                    status="skipped",
                    started_at=started_at,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    summary="Human approval not required for this run.",
                    output={"approval_status": "not_required"},
                )
            )
            return {"approval_status": "not_required", "timeline": timeline}

        if current_status in ("approved", "rejected"):
            return {}

        try:
            decision = interrupt(
                {
                    "execution_id": state.get("execution_id"),
                    "proposed_action": state.get("proposed_action"),
                }
            )
        except GraphInterrupt:
            raise
        except Exception as exc:
            return self._handle_node_exception("approval_gate", exc, state, started_at, t0)

        approved = bool((decision or {}).get("approved", False))
        reviewer = str((decision or {}).get("reviewer") or "human-operator")
        reason = str((decision or {}).get("reason") or "")
        new_status = "approved" if approved else "rejected"

        timeline.append(
            build_timeline_step(
                step_id="approval-gate",
                agent="approval_gate",
                status=new_status,
                started_at=started_at,
                duration_ms=(time.perf_counter() - t0) * 1000,
                summary=f"Action {new_status} by '{reviewer}'" + (f": {reason}" if reason else "."),
                output={"approved": approved, "reviewer": reviewer, "reason": reason},
            )
        )

        update: dict[str, Any] = {
            "approval_status": new_status,
            "approval_reason": reason,
            "timeline": timeline,
        }
        if not approved:
            update["execution_result"] = {
                "executed": False,
                "status": "rejected_by_human",
                "reviewer": reviewer,
                "reason": reason or "Action rejected at human approval gate.",
            }
        return update

    async def executor_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        try:
            update = await self.executor.run(state)
            self.store.record_audit_event(
                str(state["execution_id"]),
                "action_executed",
                "executor",
                {
                    "executed": (update.get("execution_result") or {}).get("executed"),
                    "tool": (update.get("execution_result") or {}).get("tool"),
                    "status": (update.get("execution_result") or {}).get("status"),
                },
            )
            return update
        except Exception as exc:
            return self._handle_node_exception("executor", exc, state, started_at, t0)

    async def reviewer_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        try:
            update = await self.reviewer.run(state)
            self.store.record_audit_event(
                str(state["execution_id"]),
                "review_completed",
                "reviewer",
                {
                    "review_passed": update.get("review_passed"),
                    "score": (update.get("evaluation") or {}).get("overall_score"),
                },
            )
            return update
        except Exception as exc:
            return self._handle_node_exception("reviewer", exc, state, started_at, t0)

    async def error_handler_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        errors = list(state.get("errors") or [])
        timeline = list(state.get("timeline") or [])
        timeline.append(
            build_timeline_step(
                step_id="error-handler",
                agent="error_handler",
                status="completed",
                started_at=started_at,
                duration_ms=(time.perf_counter() - t0) * 1000,
                summary=f"Captured and sanitized {len(errors)} workflow error(s).",
                output={"errors": errors},
            )
        )
        return {"status": "failed", "timeline": timeline}

    async def finalizer_node(self, state: AgentState) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        errors = list(state.get("errors") or [])
        analysis = str(state.get("analysis") or "").strip()
        approval_status = str(state.get("approval_status") or "not_required")
        execution_result = dict(state.get("execution_result") or {})
        evaluation = dict(state.get("evaluation") or evaluate_workflow_state(state))

        if errors and not analysis:
            final_status = "failed"
            final_response = (
                "### Workflow Failed\n"
                "The multi-agent workflow could not complete due to an upstream error:\n\n"
                + "\n".join(f"- {err}" for err in errors)
            )
        else:
            final_status = "rejected" if approval_status == "rejected" else "completed"
            footer_lines = ["\n---\n### Governance & Execution Status"]
            if execution_result.get("executed"):
                output_info = execution_result.get("output") or {}
                footer_lines.append(
                    f"- **Authorized Action:** Executed `{execution_result.get('tool')}` -> "
                    f"`{output_info.get('relative_path', 'saved')}`"
                )
            elif approval_status == "rejected":
                footer_lines.append(
                    "- **Authorized Action:** Rejected by human reviewer; write operation withheld."
                )
            else:
                footer_lines.append(
                    f"- **Authorized Action:** `{execution_result.get('status', 'not_executed')}`"
                )
            footer_lines.append(
                f"- **Quality Evaluation Score:** `{evaluation.get('overall_score', 'n/a')}` "
                f"(Policy Compliance: `{evaluation.get('policy_compliance', 'n/a')}`)"
            )
            final_response = f"{analysis}\n" + "\n".join(footer_lines)

        timeline = list(state.get("timeline") or [])
        timeline.append(
            build_timeline_step(
                step_id="finalizer",
                agent="finalizer",
                status="failed" if final_status == "failed" else "completed",
                started_at=started_at,
                duration_ms=(time.perf_counter() - t0) * 1000,
                summary=f"Finalized response with status='{final_status}'.",
                output={"status": final_status, "overall_score": evaluation.get("overall_score")},
            )
        )
        return {
            "final_response": final_response,
            "evaluation": evaluation,
            "status": final_status,
            "timeline": timeline,
        }
