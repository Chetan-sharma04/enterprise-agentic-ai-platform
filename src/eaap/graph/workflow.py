"""Compiled LangGraph StateGraph and orchestrator service handling pause/resume."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from eaap.agents.base import build_timeline_step, utc_now_iso
from eaap.core.config import Settings
from eaap.core.logging import execution_id_ctx, get_logger, request_id_ctx
from eaap.core.security import sanitize_error
from eaap.graph.edges import route_after_approval, route_after_reviewer, route_on_error_or
from eaap.graph.nodes import GraphNodes
from eaap.graph.state import AgentState
from eaap.llm.base import BaseLLMProvider
from eaap.llm.factory import LLMProviderFactory
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.models.requests import (
    AgentRunRequest,
    AgentRunResponse,
    ApprovalDecisionRequest,
    ExecutionStep,
    TokenUsage,
)
from eaap.tools.registry import ToolRegistry

logger = get_logger("graph.workflow")


class ExecutionNotFoundError(KeyError):
    """Raised when an execution ID cannot be found in SQLite storage."""


class InvalidApprovalStateError(ValueError):
    """Raised when approve/reject is called on an execution not awaiting approval."""


def compile_agent_workflow(
    *,
    llm: BaseLLMProvider,
    registry: ToolRegistry,
    store: SQLiteMemoryStore,
    secrets_to_redact: tuple[str, ...] = (),
) -> Any:
    """Build and compile the multi-agent LangGraph state machine with SQLite checkpointing."""
    nodes = GraphNodes(
        llm=llm,
        registry=registry,
        store=store,
        secrets_to_redact=secrets_to_redact,
    )

    builder = StateGraph(AgentState)
    builder.add_node("planner", nodes.planner_node)
    builder.add_node("researcher", nodes.researcher_node)
    builder.add_node("analyst", nodes.analyst_node)
    builder.add_node("approval_gate", nodes.approval_gate_node)
    builder.add_node("executor", nodes.executor_node)
    builder.add_node("reviewer", nodes.reviewer_node)
    builder.add_node("error_handler", nodes.error_handler_node)
    builder.add_node("finalizer", nodes.finalizer_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        route_on_error_or("researcher"),
        {"researcher": "researcher", "error_handler": "error_handler"},
    )
    builder.add_conditional_edges(
        "researcher",
        route_on_error_or("analyst"),
        {"analyst": "analyst", "error_handler": "error_handler"},
    )
    builder.add_conditional_edges(
        "analyst",
        route_on_error_or("approval_gate"),
        {"approval_gate": "approval_gate", "error_handler": "error_handler"},
    )
    builder.add_conditional_edges(
        "approval_gate",
        route_after_approval,
        {
            "executor": "executor",
            "reviewer": "reviewer",
            "error_handler": "error_handler",
        },
    )
    builder.add_conditional_edges(
        "executor",
        route_on_error_or("reviewer"),
        {"reviewer": "reviewer", "error_handler": "error_handler"},
    )
    builder.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {
            "planner": "planner",
            "finalizer": "finalizer",
            "error_handler": "error_handler",
        },
    )
    builder.add_edge("error_handler", "finalizer")
    builder.add_edge("finalizer", END)

    checkpointer = store.create_checkpointer()
    return builder.compile(checkpointer=checkpointer)


class EAAPOrchestrator:
    """High-level workflow runner managing correlation IDs, persistence, and HITL resume."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SQLiteMemoryStore,
        registry: ToolRegistry,
        llm_override: BaseLLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.registry = registry
        self.llm_override = llm_override

    def _build_compiled_graph(
        self, provider_name: str | None, model_name: str | None
    ) -> tuple[Any, BaseLLMProvider]:
        llm = self.llm_override or LLMProviderFactory.create(
            provider=provider_name,
            model=model_name,
            settings=self.settings,
        )
        secrets: tuple[str, ...] = (
            (self.settings.openai_api_key.get_secret_value(),)
            if self.settings.openai_api_key
            else ()
        )
        compiled = compile_agent_workflow(
            llm=llm,
            registry=self.registry,
            store=self.store,
            secrets_to_redact=secrets,
        )
        return compiled, llm

    def _prepare_run_state(
        self,
        req: AgentRunRequest,
        *,
        execution_id: str,
        request_id: str,
        conversation_id: str,
    ) -> tuple[Any, BaseLLMProvider, AgentState]:
        self.store.ensure_conversation(conversation_id, req.query)
        recent_messages = self.store.get_recent_messages(conversation_id, limit=6)
        self.store.add_message(
            conversation_id=conversation_id,
            role="user",
            content=req.query,
            execution_id=execution_id,
        )

        compiled, llm = self._build_compiled_graph(req.provider, req.model)
        self.store.record_audit_event(
            execution_id,
            "workflow_started",
            "api_gateway",
            {
                "provider": llm.provider_name,
                "model": llm.model_name,
                "require_approval": req.require_approval,
            },
        )

        initial_state: AgentState = {
            "request_id": request_id,
            "execution_id": execution_id,
            "conversation_id": conversation_id,
            "user_query": req.query,
            "provider": llm.provider_name,
            "model": llm.model_name,
            "require_approval": req.require_approval,
            "conversation_context": recent_messages,
            "plan": [],
            "proposed_filename": "",
            "research_results": [],
            "analysis": "",
            "proposed_action": {},
            "execution_result": {},
            "approval_required": req.require_approval,
            "approval_status": "pending" if req.require_approval else "not_required",
            "approval_reason": "",
            "final_response": "",
            "timeline": [],
            "errors": [],
            "retry_count": 0,
            "max_retries": self.settings.max_retries,
            "review_passed": False,
            "review_feedback": "",
            "evaluation": {},
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "status": "running",
        }
        return compiled, llm, initial_state

    def _finalize_run_snapshot(
        self,
        *,
        compiled: Any,
        config: dict[str, Any],
        execution_id: str,
        request_id: str,
        conversation_id: str,
        provider_name: str,
        model_name: str,
        created_at: datetime,
        elapsed_ms: float,
    ) -> AgentRunResponse:
        snapshot = compiled.get_state(config)
        final_values = dict(snapshot.values)
        paused = bool(snapshot.next)

        if paused:
            timeline = list(final_values.get("timeline") or [])
            timeline.append(
                build_timeline_step(
                    step_id="approval-gate-wait",
                    agent="approval_gate",
                    status="waiting_approval",
                    started_at=utc_now_iso(),
                    duration_ms=0.0,
                    summary="Paused at HITL approval gate awaiting human decision.",
                    output=final_values.get("proposed_action"),
                )
            )
            final_values["timeline"] = timeline
            final_values["status"] = "awaiting_approval"
            self.store.record_audit_event(
                execution_id,
                "approval_requested",
                "approval_gate",
                {"tool": (final_values.get("proposed_action") or {}).get("tool")},
            )
        else:
            self._persist_completion_memory(conversation_id, execution_id, final_values)

        response = self._build_response(
            execution_id=execution_id,
            request_id=request_id,
            conversation_id=conversation_id,
            provider=provider_name,
            model=model_name,
            state_values=final_values,
            total_duration_ms=elapsed_ms,
            created_at=created_at,
            updated_at=datetime.now(UTC),
        )
        self.store.save_execution(response.model_dump(mode="json"))
        return response

    @staticmethod
    def _next_stage_hint(
        node_name: str, update: dict[str, Any], *, require_approval: bool
    ) -> tuple[str | None, str]:
        if update.get("status") == "failed" and update.get("errors"):
            return ("error_handler", "Error Handler is sanitizing and recovering...")
        if node_name == "planner":
            return ("researcher", "Researcher Agent is searching knowledge base & tools...")
        if node_name == "researcher":
            return ("analyst", "Analyst Agent is synthesizing insights & drafting report...")
        if node_name == "analyst":
            if require_approval and update.get("approval_required", True):
                return ("approval_gate", "Approval Gate is preparing artifact for review...")
            return ("approval_gate", "Approval Gate is verifying execution policy...")
        if node_name == "approval_gate":
            if update.get("approval_status") == "rejected":
                return ("reviewer", "Reviewer Agent is validating rejected-action report...")
            return ("executor", "Executor Agent is performing authorized action...")
        if node_name == "executor":
            return ("reviewer", "Reviewer Agent is validating evidence grounding & policy...")
        if node_name == "reviewer":
            if not update.get("review_passed", False) and int(update.get("retry_count", 0)) <= int(
                update.get("max_retries", 2)
            ):
                return ("planner", "Planner Agent is refining plan after review feedback...")
            return ("finalizer", "Finalizer is assembling final response & audit log...")
        if node_name == "error_handler":
            return ("finalizer", "Finalizer is assembling error summary...")
        return (None, "")

    async def run(self, req: AgentRunRequest) -> AgentRunResponse:
        execution_id = f"exec-{uuid.uuid4().hex[:12]}"
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        conversation_id = req.conversation_id or f"conv-{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(UTC)

        req_tok = request_id_ctx.set(request_id)
        exec_tok = execution_id_ctx.set(execution_id)
        t0 = time.perf_counter()

        try:
            compiled, llm, initial_state = self._prepare_run_state(
                req,
                execution_id=execution_id,
                request_id=request_id,
                conversation_id=conversation_id,
            )
            config = {"configurable": {"thread_id": execution_id}}
            await compiled.ainvoke(initial_state, config=config)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
            return self._finalize_run_snapshot(
                compiled=compiled,
                config=config,
                execution_id=execution_id,
                request_id=request_id,
                conversation_id=conversation_id,
                provider_name=llm.provider_name,
                model_name=llm.model_name,
                created_at=created_at,
                elapsed_ms=elapsed_ms,
            )
        finally:
            request_id_ctx.reset(req_tok)
            execution_id_ctx.reset(exec_tok)

    async def run_stream(self, req: AgentRunRequest) -> AsyncIterator[dict[str, Any]]:
        """Execute workflow while yielding real-time per-agent progress events."""
        execution_id = f"exec-{uuid.uuid4().hex[:12]}"
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        conversation_id = req.conversation_id or f"conv-{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(UTC)

        req_tok = request_id_ctx.set(request_id)
        exec_tok = execution_id_ctx.set(execution_id)
        t0 = time.perf_counter()

        try:
            compiled, llm, initial_state = self._prepare_run_state(
                req,
                execution_id=execution_id,
                request_id=request_id,
                conversation_id=conversation_id,
            )
            yield {
                "type": "stage_started",
                "execution_id": execution_id,
                "agent": "planner",
                "message": "Planner Agent is decomposing your request...",
            }

            config = {"configurable": {"thread_id": execution_id}}
            async for chunk in compiled.astream(
                initial_state, config=config, stream_mode="updates"
            ):
                for node_name, raw_update in chunk.items():
                    if node_name == "__interrupt__" or not isinstance(raw_update, dict):
                        continue
                    timeline = raw_update.get("timeline") or []
                    latest_step = timeline[-1] if timeline else None
                    next_agent, next_msg = self._next_stage_hint(
                        node_name,
                        raw_update,
                        require_approval=req.require_approval,
                    )
                    yield {
                        "type": "stage_completed",
                        "execution_id": execution_id,
                        "agent": node_name,
                        "step": latest_step,
                        "next_agent": next_agent,
                        "next_message": next_msg,
                    }

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
            response = self._finalize_run_snapshot(
                compiled=compiled,
                config=config,
                execution_id=execution_id,
                request_id=request_id,
                conversation_id=conversation_id,
                provider_name=llm.provider_name,
                model_name=llm.model_name,
                created_at=created_at,
                elapsed_ms=elapsed_ms,
            )
            yield {"type": "complete", "execution": response.model_dump(mode="json")}
        except Exception as exc:
            yield {"type": "error", "detail": sanitize_error(exc)}
        finally:
            request_id_ctx.reset(req_tok)
            execution_id_ctx.reset(exec_tok)

    async def decide_approval(
        self,
        execution_id: str,
        *,
        approved: bool,
        decision: ApprovalDecisionRequest,
    ) -> AgentRunResponse:
        existing = self.store.get_execution(execution_id)
        if existing is None:
            raise ExecutionNotFoundError(f"Execution '{execution_id}' not found.")
        if existing.get("status") != "awaiting_approval":
            raise InvalidApprovalStateError(
                f"Execution '{execution_id}' is in status '{existing.get('status')}', "
                "not 'awaiting_approval'."
            )

        request_id = str(existing["request_id"])
        conversation_id = str(existing["conversation_id"])
        provider_name = str(existing["provider"])
        model_name = str(existing["model"])

        req_tok = request_id_ctx.set(request_id)
        exec_tok = execution_id_ctx.set(execution_id)
        t0 = time.perf_counter()

        try:
            self.store.record_audit_event(
                execution_id,
                "approval_granted" if approved else "approval_rejected",
                decision.reviewer,
                {"reason": decision.reason or ""},
            )

            compiled, _ = self._build_compiled_graph(provider_name, model_name)
            config = {"configurable": {"thread_id": execution_id}}
            await compiled.ainvoke(
                Command(
                    resume={
                        "approved": approved,
                        "reviewer": decision.reviewer,
                        "reason": decision.reason or "",
                    }
                ),
                config=config,
            )
            snapshot = compiled.get_state(config)
            final_values = dict(snapshot.values)
            self._persist_completion_memory(conversation_id, execution_id, final_values)

            resume_ms = (time.perf_counter() - t0) * 1000
            total_ms = round(float(existing.get("total_duration_ms", 0.0)) + resume_ms, 3)

            response = self._build_response(
                execution_id=execution_id,
                request_id=request_id,
                conversation_id=conversation_id,
                provider=provider_name,
                model=model_name,
                state_values=final_values,
                total_duration_ms=total_ms,
                created_at=datetime.fromisoformat(str(existing["created_at"])),
                updated_at=datetime.now(UTC),
            )
            self.store.save_execution(response.model_dump(mode="json"))
            return response
        finally:
            request_id_ctx.reset(req_tok)
            execution_id_ctx.reset(exec_tok)

    async def decide_approval_stream(
        self,
        execution_id: str,
        *,
        approved: bool,
        decision: ApprovalDecisionRequest,
    ) -> AsyncIterator[dict[str, Any]]:
        """Resume HITL workflow while yielding real-time executor/reviewer/finalizer events."""
        existing = self.store.get_execution(execution_id)
        if existing is None:
            raise ExecutionNotFoundError(f"Execution '{execution_id}' not found.")
        if existing.get("status") != "awaiting_approval":
            raise InvalidApprovalStateError(
                f"Execution '{execution_id}' is in status '{existing.get('status')}', "
                "not 'awaiting_approval'."
            )

        request_id = str(existing["request_id"])
        conversation_id = str(existing["conversation_id"])
        provider_name = str(existing["provider"])
        model_name = str(existing["model"])

        req_tok = request_id_ctx.set(request_id)
        exec_tok = execution_id_ctx.set(execution_id)
        t0 = time.perf_counter()

        try:
            self.store.record_audit_event(
                execution_id,
                "approval_granted" if approved else "approval_rejected",
                decision.reviewer,
                {"reason": decision.reason or ""},
            )
            yield {
                "type": "stage_started",
                "execution_id": execution_id,
                "agent": "executor" if approved else "reviewer",
                "message": (
                    "Executor Agent is performing authorized action..."
                    if approved
                    else "Reviewer Agent is finalizing without file write..."
                ),
            }

            compiled, _ = self._build_compiled_graph(provider_name, model_name)
            config = {"configurable": {"thread_id": execution_id}}
            async for chunk in compiled.astream(
                Command(
                    resume={
                        "approved": approved,
                        "reviewer": decision.reviewer,
                        "reason": decision.reason or "",
                    }
                ),
                config=config,
                stream_mode="updates",
            ):
                for node_name, raw_update in chunk.items():
                    if node_name == "__interrupt__" or not isinstance(raw_update, dict):
                        continue
                    timeline = raw_update.get("timeline") or []
                    latest_step = timeline[-1] if timeline else None
                    next_agent, next_msg = self._next_stage_hint(
                        node_name,
                        raw_update,
                        require_approval=bool(existing.get("approval_required", True)),
                    )
                    yield {
                        "type": "stage_completed",
                        "execution_id": execution_id,
                        "agent": node_name,
                        "step": latest_step,
                        "next_agent": next_agent,
                        "next_message": next_msg,
                    }

            snapshot = compiled.get_state(config)
            final_values = dict(snapshot.values)
            self._persist_completion_memory(conversation_id, execution_id, final_values)

            resume_ms = (time.perf_counter() - t0) * 1000
            total_ms = round(float(existing.get("total_duration_ms", 0.0)) + resume_ms, 3)

            response = self._build_response(
                execution_id=execution_id,
                request_id=request_id,
                conversation_id=conversation_id,
                provider=provider_name,
                model=model_name,
                state_values=final_values,
                total_duration_ms=total_ms,
                created_at=datetime.fromisoformat(str(existing["created_at"])),
                updated_at=datetime.now(UTC),
            )
            self.store.save_execution(response.model_dump(mode="json"))
            yield {"type": "complete", "execution": response.model_dump(mode="json")}
        except Exception as exc:
            yield {"type": "error", "detail": sanitize_error(exc)}
        finally:
            request_id_ctx.reset(req_tok)
            execution_id_ctx.reset(exec_tok)

    def get_execution(self, execution_id: str) -> AgentRunResponse:
        record = self.store.get_execution(execution_id)
        if record is None:
            raise ExecutionNotFoundError(f"Execution '{execution_id}' not found.")
        record["audit_events"] = self.store.get_audit_events(execution_id)
        return AgentRunResponse.model_validate(record)

    def _persist_completion_memory(
        self, conversation_id: str, execution_id: str, state_values: dict[str, Any]
    ) -> None:
        final_response = str(state_values.get("final_response") or "").strip()
        if final_response:
            self.store.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=final_response,
                execution_id=execution_id,
            )
            self.store.add_long_term_memory(
                topic=str(state_values.get("user_query") or "analysis")[:120],
                summary=str(state_values.get("analysis") or final_response)[:800],
                source_execution_id=execution_id,
            )
        self.store.record_audit_event(
            execution_id,
            "workflow_finished",
            "finalizer",
            {
                "status": state_values.get("status", "completed"),
                "score": (state_values.get("evaluation") or {}).get("overall_score"),
            },
        )

    def _build_response(
        self,
        *,
        execution_id: str,
        request_id: str,
        conversation_id: str,
        provider: str,
        model: str,
        state_values: dict[str, Any],
        total_duration_ms: float,
        created_at: datetime,
        updated_at: datetime,
    ) -> AgentRunResponse:
        raw_timeline = list(state_values.get("timeline") or [])
        timeline = [ExecutionStep.model_validate(step) for step in raw_timeline]
        tokens = TokenUsage.model_validate(state_values.get("token_usage") or {})
        audit_events = self.store.get_audit_events(execution_id)

        return AgentRunResponse(
            execution_id=execution_id,
            request_id=request_id,
            conversation_id=conversation_id,
            status=state_values.get("status", "completed"),
            provider=provider,
            model=model,
            user_query=str(state_values.get("user_query") or ""),
            plan=list(state_values.get("plan") or []),
            research_results=list(state_values.get("research_results") or []),
            analysis=str(state_values.get("analysis") or ""),
            proposed_action=dict(state_values.get("proposed_action") or {}),
            execution_result=dict(state_values.get("execution_result") or {}),
            approval_required=bool(state_values.get("approval_required", False)),
            approval_status=state_values.get("approval_status", "not_required"),
            approval_reason=str(state_values.get("approval_reason") or ""),
            final_response=str(state_values.get("final_response") or ""),
            timeline=timeline,
            audit_events=audit_events,
            evaluation=dict(state_values.get("evaluation") or {}),
            total_tokens=tokens,
            total_duration_ms=total_duration_ms,
            errors=list(state_values.get("errors") or []),
            created_at=created_at,
            updated_at=updated_at,
        )
