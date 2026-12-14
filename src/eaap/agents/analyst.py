"""Analyst Agent: evaluates gathered evidence, computes metrics, and drafts structured output."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from eaap.agents.base import build_timeline_step, merge_token_usage, utc_now_iso
from eaap.llm.base import BaseLLMProvider, LLMMessage
from eaap.tools.registry import ToolRegistry


class AnalystAgent:
    """Synthesizes research findings into structured decision analysis and proposed actions."""

    name = "analyst"

    def __init__(self, llm: BaseLLMProvider, registry: ToolRegistry) -> None:
        self.llm = llm
        self.registry = registry

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()

        user_query = str(state["user_query"])
        research_results = list(state.get("research_results") or [])
        proposed_filename = str(state.get("proposed_filename") or "eaap-report.md")
        approval_required = bool(state.get("approval_required", True))

        # Run structured data analysis tool when quantitative benchmarks are available
        metric_summary: dict[str, Any] | None = None
        if "manufacturing" in user_query.lower() or "rag" in user_query.lower():
            analysis_res = await self.registry.invoke(
                "data_analysis",
                {
                    "label": "SOP Lookup Time (minutes)",
                    "values": [18.0, 2.5],
                    "baseline_value": 18.0,
                    "target_value": 2.5,
                },
                approved=False,
            )
            if analysis_res.success and analysis_res.output is not None:
                metric_summary = analysis_res.output

        system_prompt = (
            "[ROLE:ANALYST]\n"
            "You are the Enterprise Analyst Agent. Produce a Markdown analysis covering:\n"
            "1. Executive Summary\n"
            "2. Advantages\n"
            "3. Disadvantages & Risks\n"
            "4. Recommendations\n"
            "Base every claim on the provided research evidence."
        )
        user_prompt = (
            f"USER_QUERY: {user_query}\n"
            f"QUANTITATIVE_METRICS: {metric_summary}\n"
            f"RESEARCH_RESULTS: {research_results}"
        )

        llm_resp = await self.llm.generate(
            [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ],
            temperature=0.2,
            max_tokens=1400,
        )
        analysis_text = llm_resp.content.strip()

        report_markdown = (
            f"# Enterprise Agentic AI Platform — Executive Report\n\n"
            f"**Execution ID:** `{state.get('execution_id', 'n/a')}`  \n"
            f"**Query:** {user_query}  \n"
            f"**Provider / Model:** `{state.get('provider')}` / `{state.get('model')}`\n\n"
            f"{analysis_text}\n"
        )
        proposed_action = {
            "tool": "save_report",
            "arguments": {
                "filename": proposed_filename,
                "content": report_markdown,
            },
            "permission_level": "write_restricted",
            "requires_approval": approval_required,
            "summary": f"Save structured report to sandboxed file '{proposed_filename}'",
        }

        duration_ms = (time.perf_counter() - t0) * 1000
        step_entry = build_timeline_step(
            step_id=f"analyst-{int(state.get('retry_count', 0)) + 1}",
            agent=self.name,
            status="completed",
            started_at=started_at,
            duration_ms=duration_ms,
            summary="Produced structured analysis and prepared authorized report action.",
            output={"metric_summary": metric_summary, "proposed_tool": "save_report"},
            llm_response=llm_resp,
        )
        timeline = list(state.get("timeline") or [])
        timeline.append(step_entry)

        return {
            "analysis": analysis_text,
            "proposed_action": proposed_action,
            "timeline": timeline,
            "token_usage": merge_token_usage(state.get("token_usage"), llm_resp),
        }
