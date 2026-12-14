"""Deterministic Mock LLM provider for offline testing and ₹0 local development."""

from __future__ import annotations

import json
import re
import time

from eaap.llm.base import BaseLLMProvider, LLMMessage, LLMResponse


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (cleaned[:48] or "executive-report").strip("-")


class MockLLMProvider(BaseLLMProvider):
    """Deterministic, role-aware LLM provider with zero external API calls."""

    provider_name = "mock"

    def __init__(self, model_name: str = "eaap-mock-v1") -> None:
        self.model_name = model_name

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        start = time.perf_counter()
        system_text = "\n".join(m.content for m in messages if m.role == "system")
        user_text = "\n".join(m.content for m in messages if m.role == "user")
        combined = f"{system_text}\n{user_text}"

        if "[ROLE:PLANNER]" in system_text:
            content = self._plan_response(user_text)
        elif "[ROLE:RESEARCHER]" in system_text:
            content = self._research_response(user_text)
        elif "[ROLE:ANALYST]" in system_text:
            content = self._analyst_response(user_text)
        elif "[ROLE:EXECUTOR]" in system_text:
            content = self._executor_response(user_text)
        elif "[ROLE:REVIEWER]" in system_text:
            content = self._reviewer_response(user_text)
        else:
            content = json.dumps(
                {
                    "summary": "Mock LLM deterministic completion.",
                    "input_excerpt": user_text[:160],
                }
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        prompt_tokens = _estimate_tokens(combined)
        completion_tokens = _estimate_tokens(content)
        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=elapsed_ms,
            raw_metadata={"deterministic": True, "temperature": temperature},
        )

    @staticmethod
    def _extract_field(text: str, label: str) -> str:
        pattern = re.compile(rf"^{re.escape(label)}:\s*(.+)$", re.MULTILINE)
        match = pattern.search(text)
        return match.group(1).strip() if match else ""

    def _plan_response(self, user_text: str) -> str:
        query = self._extract_field(user_text, "USER_QUERY") or user_text.strip()
        lowered = query.lower()

        research_tools = ["knowledge_lookup", "document_search", "datetime_utility"]
        if any(
            w in lowered for w in ("rag", "manufacturing", "cost", "roi", "calculat", "%", "metric")
        ):
            research_tools.append("calculator")
        if any(w in lowered for w in ("status", "task", "workflow", "execution")):
            research_tools.append("task_status")

        plan = [
            {
                "step_id": "step-1",
                "agent": "researcher",
                "objective": (
                    f"Gather enterprise knowledge base records and tool metrics for: {query}"
                ),
                "tools": research_tools,
            },
            {
                "step_id": "step-2",
                "agent": "analyst",
                "objective": (
                    "Evaluate advantages, disadvantages, operational risks, "
                    "and quantitative trade-offs."
                ),
                "tools": ["data_analysis"],
            },
            {
                "step_id": "step-3",
                "agent": "executor",
                "objective": (
                    "Persist an executive summary markdown report to the allowlisted workspace."
                ),
                "tools": ["save_report"],
                "requires_approval": True,
            },
            {
                "step_id": "step-4",
                "agent": "reviewer",
                "objective": (
                    "Validate evidence grounding, completeness, and governance compliance."
                ),
                "tools": [],
            },
        ]
        return json.dumps(
            {
                "intent": "enterprise_decision_analysis",
                "approval_required": True,
                "proposed_filename": f"{_slugify(query)}-report.md",
                "steps": plan,
            }
        )

    def _research_response(self, user_text: str) -> str:
        query = self._extract_field(user_text, "USER_QUERY") or "Enterprise query"
        has_mfg = "manufacturing" in user_text.lower() or "rag" in user_text.lower()
        summary = (
            "Consolidated local knowledge base articles (KB-MFG-001, KB-SEC-002), "
            "structured KB records, and lookup-time benchmarks for manufacturing RAG."
            if has_mfg
            else (
                "Synthesized available local knowledge records and safe tool outputs "
                f"for: {query}."
            )
        )
        return json.dumps(
            {
                "research_summary": summary,
                "key_citations": ["KB-MFG-001", "KB-SEC-002", "KB-001", "KB-002"]
                if has_mfg
                else ["KB-003", "KB-SEC-002"],
            }
        )

    def _analyst_response(self, user_text: str) -> str:
        query = self._extract_field(user_text, "USER_QUERY") or user_text.strip()
        lowered = query.lower()

        if "manufacturing" in lowered and "rag" in lowered:
            return (
                "### Executive Summary\n"
                "Implementing an enterprise Retrieval-Augmented Generation (RAG) platform in a "
                "manufacturing organization delivers substantial operational gains across "
                "maintenance troubleshooting, SOP compliance, and technician onboarding, "
                "provided teams address document-parsing complexity and Engineering Change "
                "Order (ECO) revision governance.\n\n"
                "### Advantages\n"
                "1. **Faster Maintenance & Reduced Downtime (KB-MFG-001 / KB-001)**: Cuts "
                "average manual SOP and OEM manual lookup time from ~18.0 minutes to ~2.5 "
                "minutes per incident (~86.1% search-time reduction) and supports an estimated "
                "~14.5% downtime reduction.\n"
                "2. **Standardized Quality & Auditability**: Delivers citation-backed "
                "instructions aligned with ISO 9001, OSHA, and IATF 16949 across shifts.\n"
                "3. **Intellectual Property Protection**: Local-first or VPC-hosted RAG keeps "
                "proprietary CAD notes, tooling tolerances, and vendor contracts off public "
                "model endpoints.\n"
                "4. **Accelerated Technician Onboarding**: Junior engineers query institutional "
                "failure logs naturally.\n\n"
                "### Disadvantages & Risks\n"
                "1. **Multimodal Parsing Complexity (KB-002)**: Plant manuals rely heavily on "
                "CAD tables, wiring diagrams, and scanned forms requiring OCR and "
                "layout-aware chunking.\n"
                "2. **Revision Drift / Stale ECO Risk**: Indexing superseded SOP revisions can "
                "cause unsafe shop-floor guidance unless metadata versioning and automated ECO "
                "re-indexing are enforced.\n"
                "3. **System Silos & Governance Overhead**: Bridging ERP/MES/PLM access "
                "controls and maintaining evaluation sets requires data engineering effort.\n"
                "4. **Shop-Floor Connectivity Constraints**: Air-gapped plants require edge "
                "caching or quantized local LLMs.\n\n"
                "### Recommendations\n"
                "- Start with a scoped pilot on 1–2 non-safety-critical maintenance lines "
                "using metadata filters (`plant_id`, `machine_model`, `eco_revision`).\n"
                "- Enforce human-in-the-loop (HITL) approval gates (KB-SEC-002) before "
                "writing work orders or persisting operational changes.\n"
                "- Pair quantitative retrieval checks with periodic SME review before scaling."
            )

        return (
            "### Executive Summary\n"
            f"Evaluated the request: **{query}** using gathered local evidence "
            "and structured analysis tools.\n\n"
            "### Advantages\n"
            "- Improves decision consistency via traceable retrieval and typed tools.\n"
            "- Preserves provider independence (Mock, Ollama, OpenAI) at ₹0 local cost.\n"
            "- Enforces allowlisted execution with HITL governance before writes.\n\n"
            "### Disadvantages & Risks\n"
            "- Coverage depends on curated local knowledge-base freshness and metadata.\n"
            "- Requires periodic evaluation and revision controls to prevent stale data.\n\n"
            "### Recommendations\n"
            "- Validate pilot scope against operational metrics and keep HITL write gates."
        )

    def _executor_response(self, user_text: str) -> str:
        return json.dumps(
            {
                "action_summary": (
                    "Prepared sanitized markdown report payload for authorized persistence."
                ),
                "status": "ready",
            }
        )

    def _reviewer_response(self, user_text: str) -> str:
        has_analysis = "ADVANTAGE" in user_text.upper() or "SUMMARY" in user_text.upper()
        has_evidence = "EVIDENCE_COUNT: 0" not in user_text
        passed = has_analysis and has_evidence
        feedback = (
            "Validated: structured analysis covers advantages, disadvantages, risks, "
            "recommendations, cites evidence, and complies with tool-allowlist/HITL policies."
            if passed
            else "Review failed: insufficient structured analysis or missing tool evidence."
        )
        return json.dumps(
            {"passed": passed, "feedback": feedback, "confidence": 0.94 if passed else 0.4}
        )
