"""Executor Agent: performs authorized, allowlisted actions after approval checks."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from eaap.agents.base import build_timeline_step, merge_token_usage, utc_now_iso
from eaap.llm.base import BaseLLMProvider, LLMMessage
from eaap.tools.registry import ToolRegistry


class ExecutorAgent:
    """Executes authorized actions strictly through the allowlisted `ToolRegistry`."""

    name = "executor"

    def __init__(self, llm: BaseLLMProvider, registry: ToolRegistry) -> None:
        self.llm = llm
        self.registry = registry

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()

        approval_required = bool(state.get("approval_required", True))
        approval_status = str(state.get("approval_status") or "not_required")
        proposed_action = dict(state.get("proposed_action") or {})
        timeline = list(state.get("timeline") or [])

        # Defense-in-depth policy gate inside Executor
        if approval_required and approval_status != "approved":
            duration_ms = (time.perf_counter() - t0) * 1000
            step_entry = build_timeline_step(
                step_id=f"executor-{int(state.get('retry_count', 0)) + 1}",
                agent=self.name,
                status="skipped",
                started_at=started_at,
                duration_ms=duration_ms,
                summary=f"Execution withheld: approval_status='{approval_status}'.",
                output={"executed": False, "status": f"withheld_{approval_status}"},
            )
            timeline.append(step_entry)
            return {
                "execution_result": {
                    "executed": False,
                    "status": f"withheld_{approval_status}",
                    "reason": "Human approval required before running write_restricted tool.",
                },
                "timeline": timeline,
            }

        tool_name = str(proposed_action.get("tool") or "")
        tool_args = dict(proposed_action.get("arguments") or {})
        if not tool_name:
            duration_ms = (time.perf_counter() - t0) * 1000
            step_entry = build_timeline_step(
                step_id=f"executor-{int(state.get('retry_count', 0)) + 1}",
                agent=self.name,
                status="skipped",
                started_at=started_at,
                duration_ms=duration_ms,
                summary="No proposed tool execution required.",
                output={"executed": False, "status": "no_action"},
            )
            timeline.append(step_entry)
            return {
                "execution_result": {"executed": False, "status": "no_action"},
                "timeline": timeline,
            }

        llm_resp = await self.llm.generate(
            [
                LLMMessage(
                    role="system",
                    content=(
                        "[ROLE:EXECUTOR]\n"
                        "Summarize authorized tool execution plan concisely in JSON."
                    ),
                ),
                LLMMessage(
                    role="user",
                    content=f"TOOL: {tool_name}\nAPPROVAL_STATUS: {approval_status}",
                ),
            ],
            temperature=0.0,
            json_mode=True,
        )

        is_approved = (not approval_required) or (approval_status == "approved")
        tool_result = await self.registry.invoke(tool_name, tool_args, approved=is_approved)

        duration_ms = (time.perf_counter() - t0) * 1000
        status = "completed" if tool_result.success else "failed"
        summary = (
            f"Executed '{tool_name}' successfully ({tool_result.output.get('relative_path')})."
            if tool_result.success and tool_result.output
            else f"Tool '{tool_name}' failed: {tool_result.error}"
        )

        step_entry = build_timeline_step(
            step_id=f"executor-{int(state.get('retry_count', 0)) + 1}",
            agent=self.name,
            status=status,
            started_at=started_at,
            duration_ms=duration_ms,
            summary=summary,
            output=tool_result.model_dump(),
            llm_response=llm_resp,
        )
        timeline.append(step_entry)

        errors = list(state.get("errors") or [])
        if not tool_result.success and tool_result.error:
            errors.append(tool_result.error)

        return {
            "execution_result": {
                "executed": tool_result.success,
                "status": "completed" if tool_result.success else "failed",
                "tool": tool_name,
                "output": tool_result.output,
                "error": tool_result.error,
                "duration_ms": tool_result.duration_ms,
            },
            "errors": errors,
            "timeline": timeline,
            "token_usage": merge_token_usage(state.get("token_usage"), llm_resp),
        }
