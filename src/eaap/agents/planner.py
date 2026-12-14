"""Planner Agent: decomposes user intent into an executable multi-agent task plan."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from typing import Any

from eaap.agents.base import build_timeline_step, merge_token_usage, utc_now_iso
from eaap.llm.base import BaseLLMProvider, LLMMessage


def _fallback_slug(query: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
    return f"{(cleaned[:48] or 'eaap-analysis').strip('-')}-report.md"


class PlannerAgent:
    """Understands intent, inspects available tools, and generates the task plan."""

    name = "planner"

    def __init__(self, llm: BaseLLMProvider, available_tools: list[str]) -> None:
        self.llm = llm
        self.available_tools = available_tools

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()

        user_query = str(state["user_query"])
        retry_count = int(state.get("retry_count", 0))
        review_feedback = str(state.get("review_feedback") or "")
        recent_messages = state.get("conversation_context") or []
        require_approval = bool(state.get("require_approval", True))

        history_lines = "\n".join(
            f"- {m.get('role', 'user')}: {str(m.get('content', ''))[:160]}"
            for m in recent_messages[-4:]
        )

        system_prompt = (
            "[ROLE:PLANNER]\n"
            "You are the Enterprise Planning Agent. Decompose the user's request into a JSON plan\n"
            "assigned to specialist agents: researcher, analyst, executor, reviewer.\n"
            f"Available allowlisted tools: {', '.join(self.available_tools)}.\n"
            'Return JSON keys: "intent", "approval_required" (bool), "proposed_filename" (.md),\n'
            'and "steps" (list of {step_id, agent, objective, tools}).'
        )
        user_prompt = (
            f"USER_QUERY: {user_query}\n"
            f"RETRY_ATTEMPT: {retry_count}\n"
            f"PRIOR_REVIEW_FEEDBACK: {review_feedback or 'None'}\n"
            f"RECENT_CONVERSATION:\n{history_lines or 'None'}"
        )

        llm_resp = await self.llm.generate(
            [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ],
            temperature=0.1,
            json_mode=True,
        )

        plan_steps: list[dict[str, Any]]
        proposed_filename = _fallback_slug(user_query)
        plan_requests_approval = True

        try:
            parsed = self.llm.parse_json_payload(llm_resp.content)
            raw_steps = parsed.get("steps")
            if isinstance(raw_steps, list) and raw_steps:
                plan_steps = [dict(step) for step in raw_steps]
            else:
                raise ValueError("Missing steps list in planner output.")
            if isinstance(parsed.get("proposed_filename"), str) and parsed[
                "proposed_filename"
            ].endswith(".md"):
                proposed_filename = parsed["proposed_filename"]
            plan_requests_approval = bool(parsed.get("approval_required", True))
        except Exception:
            plan_steps = [
                {
                    "step_id": "step-1",
                    "agent": "researcher",
                    "objective": (
                        f"Gather local enterprise knowledge and tool data for: {user_query}"
                    ),
                    "tools": ["knowledge_lookup", "document_search", "datetime_utility"],
                },
                {
                    "step_id": "step-2",
                    "agent": "analyst",
                    "objective": "Evaluate benefits, risks, and quantitative trade-offs.",
                    "tools": ["data_analysis"],
                },
                {
                    "step_id": "step-3",
                    "agent": "executor",
                    "objective": "Save executive markdown report to allowlisted workspace.",
                    "tools": ["save_report"],
                    "requires_approval": True,
                },
                {
                    "step_id": "step-4",
                    "agent": "reviewer",
                    "objective": "Validate grounding, completeness, and policy compliance.",
                    "tools": [],
                },
            ]

        approval_required = bool(require_approval and plan_requests_approval)
        duration_ms = (time.perf_counter() - t0) * 1000
        step_entry = build_timeline_step(
            step_id=f"planner-{retry_count + 1}",
            agent=self.name,
            status="completed",
            started_at=started_at,
            duration_ms=duration_ms,
            summary=(
                f"Created {len(plan_steps)}-step execution plan "
                f"(approval_required={approval_required})."
            ),
            output={"proposed_filename": proposed_filename, "steps": plan_steps},
            llm_response=llm_resp,
        )

        timeline = list(state.get("timeline") or [])
        timeline.append(step_entry)

        return {
            "plan": plan_steps,
            "proposed_filename": proposed_filename,
            "approval_required": approval_required,
            "approval_status": "pending" if approval_required else "not_required",
            "timeline": timeline,
            "token_usage": merge_token_usage(state.get("token_usage"), llm_resp),
        }
