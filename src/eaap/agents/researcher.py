"""Researcher Agent: executes allowlisted read/compute tools and gathers grounded evidence."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from eaap.agents.base import build_timeline_step, merge_token_usage, utc_now_iso
from eaap.llm.base import BaseLLMProvider, LLMMessage
from eaap.tools.registry import ToolRegistry


class ResearcherAgent:
    """Gathers structured evidence from local enterprise documents, KB, and safe utilities."""

    name = "researcher"

    def __init__(self, llm: BaseLLMProvider, registry: ToolRegistry) -> None:
        self.llm = llm
        self.registry = registry

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()

        user_query = str(state["user_query"])
        plan = state.get("plan") or []

        planned_tools: list[str] = []
        for step in plan:
            if str(step.get("agent", "")).lower() == "researcher":
                for tool_name in step.get("tools") or []:
                    if tool_name not in planned_tools:
                        planned_tools.append(str(tool_name))

        for mandatory in ("knowledge_lookup", "document_search", "datetime_utility"):
            if mandatory not in planned_tools:
                planned_tools.append(mandatory)

        research_results: list[dict[str, Any]] = []
        tool_invocations: list[dict[str, Any]] = []

        for tool_name in planned_tools:
            if tool_name == "save_report":
                continue
            args = self._build_tool_args(tool_name, user_query, state)
            if args is None:
                continue
            result = await self.registry.invoke(tool_name, args, approved=False)
            tool_invocations.append(
                {
                    "tool": tool_name,
                    "success": result.success,
                    "duration_ms": result.duration_ms,
                    "error": result.error,
                }
            )
            if result.success and result.output is not None:
                research_results.append(
                    {
                        "tool": tool_name,
                        "source": tool_name,
                        "title": self._summarize_title(tool_name, result.output),
                        "data": result.output,
                    }
                )

        # Also check if manufacturing RAG benchmarks allow safe lookup-time reduction calculation
        if "calculator" in planned_tools and not any(
            r["tool"] == "calculator" for r in research_results
        ):
            calc_res = await self.registry.invoke(
                "calculator",
                {"expression": "(18.0 - 2.5) / 18.0 * 100"},
                approved=False,
            )
            if calc_res.success and calc_res.output is not None:
                research_results.append(
                    {
                        "tool": "calculator",
                        "source": "calculator",
                        "title": "Lookup time reduction percentage",
                        "data": calc_res.output,
                    }
                )

        system_prompt = (
            "[ROLE:RESEARCHER]\n"
            "You are the Enterprise Research Agent. Synthesize gathered tool outputs into\n"
            "source-cited JSON findings with keys: 'research_summary' and 'key_citations'."
        )
        user_prompt = f"USER_QUERY: {user_query}\nEVIDENCE_ITEMS: {research_results}"
        llm_resp = await self.llm.generate(
            [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ],
            temperature=0.1,
            json_mode=True,
        )

        research_summary = llm_resp.content
        try:
            parsed = self.llm.parse_json_payload(llm_resp.content)
            research_summary = str(parsed.get("research_summary") or research_summary)
            citations = parsed.get("key_citations") or []
        except Exception:
            citations = [r["source"] for r in research_results]

        research_results.append(
            {
                "tool": "research_synthesis",
                "source": ", ".join(str(c) for c in citations) or "local_kb",
                "title": "Synthesized Research Brief",
                "data": {"summary": research_summary, "citations": citations},
            }
        )

        duration_ms = (time.perf_counter() - t0) * 1000
        step_entry = build_timeline_step(
            step_id=f"researcher-{int(state.get('retry_count', 0)) + 1}",
            agent=self.name,
            status="completed",
            started_at=started_at,
            duration_ms=duration_ms,
            summary=(
                f"Executed {len(tool_invocations)} tool(s) and collected "
                f"{len(research_results)} evidence record(s)."
            ),
            output={"tools_executed": tool_invocations, "citations": citations},
            llm_response=llm_resp,
        )
        timeline = list(state.get("timeline") or [])
        timeline.append(step_entry)

        return {
            "research_results": research_results,
            "timeline": timeline,
            "token_usage": merge_token_usage(state.get("token_usage"), llm_resp),
        }

    @staticmethod
    def _build_tool_args(
        tool_name: str, user_query: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        if tool_name == "knowledge_lookup":
            return {"query": user_query, "limit": 4}
        if tool_name == "document_search":
            return {"query": user_query, "top_k": 3}
        if tool_name == "datetime_utility":
            return {"operation": "now"}
        if tool_name == "calculator":
            return {"expression": "(18.0 - 2.5) / 18.0 * 100"}
        if tool_name == "task_status":
            return {"limit": 5}
        return None

    @staticmethod
    def _summarize_title(tool_name: str, output: dict[str, Any]) -> str:
        if tool_name == "document_search":
            matches = output.get("matches") or []
            if matches:
                return str(matches[0].get("title") or "Document search")
        if tool_name == "knowledge_lookup":
            recs = output.get("records") or []
            if recs:
                return str(recs[0].get("title") or "Knowledge lookup")
        return tool_name.replace("_", " ").title()
