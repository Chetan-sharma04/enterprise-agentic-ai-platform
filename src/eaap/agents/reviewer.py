"""Reviewer Agent: validates output completeness, evidence grounding, and policy compliance."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from eaap.agents.base import build_timeline_step, merge_token_usage, utc_now_iso
from eaap.core.evaluation import evaluate_workflow_state
from eaap.llm.base import BaseLLMProvider, LLMMessage


class ReviewerAgent:
    """Validates workflow artifacts and drives retry routing if quality checks fail."""

    name = "reviewer"

    def __init__(self, llm: BaseLLMProvider) -> None:
        self.llm = llm

    async def run(self, state: Mapping[str, Any]) -> dict[str, Any]:
        started_at = utc_now_iso()
        t0 = time.perf_counter()

        evaluation = evaluate_workflow_state(state)
        evidence_count = len(state.get("research_results") or [])
        analysis = str(state.get("analysis") or "")
        approval_status = str(state.get("approval_status") or "not_required")
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))

        llm_resp = await self.llm.generate(
            [
                LLMMessage(
                    role="system",
                    content=(
                        "[ROLE:REVIEWER]\n"
                        "Validate completeness, factual grounding, and governance compliance. "
                        'Return JSON with {"passed": bool, "feedback": str}.'
                    ),
                ),
                LLMMessage(
                    role="user",
                    content=(
                        f"EVIDENCE_COUNT: {evidence_count}\n"
                        f"APPROVAL_STATUS: {approval_status}\n"
                        f"DETERMINISTIC_EVALUATION: {evaluation}\n"
                        f"ANALYSIS:\n{analysis[:1600]}"
                    ),
                ),
            ],
            temperature=0.0,
            json_mode=True,
        )

        llm_passed = True
        llm_feedback = "Validation passed."
        try:
            parsed = self.llm.parse_json_payload(llm_resp.content)
            llm_passed = bool(parsed.get("passed", True))
            llm_feedback = str(parsed.get("feedback") or llm_feedback)
        except Exception:
            pass

        policy_ok = float(evaluation.get("policy_compliance", 1.0)) == 1.0
        review_passed = bool(evaluation.get("passed", False) and llm_passed and policy_ok)
        next_retry_count = retry_count if review_passed else retry_count + 1

        status = "completed" if review_passed else "failed"
        will_retry = (not review_passed) and (retry_count < max_retries)
        summary = (
            f"Validation passed (score={evaluation['overall_score']})."
            if review_passed
            else (
                f"Validation flagged gaps (score={evaluation['overall_score']}); routing for retry "
                f"{next_retry_count}/{max_retries}."
                if will_retry
                else f"Validation completed with warnings (score={evaluation['overall_score']})."
            )
        )

        duration_ms = (time.perf_counter() - t0) * 1000
        step_entry = build_timeline_step(
            step_id=f"reviewer-{retry_count + 1}",
            agent=self.name,
            status=status if not will_retry else "running",
            started_at=started_at,
            duration_ms=duration_ms,
            summary=summary,
            output={"evaluation": evaluation, "feedback": llm_feedback, "will_retry": will_retry},
            llm_response=llm_resp,
        )
        timeline = list(state.get("timeline") or [])
        timeline.append(step_entry)

        return {
            "review_passed": review_passed,
            "review_feedback": llm_feedback,
            "evaluation": evaluation,
            "retry_count": next_retry_count,
            "timeline": timeline,
            "token_usage": merge_token_usage(state.get("token_usage"), llm_resp),
        }
