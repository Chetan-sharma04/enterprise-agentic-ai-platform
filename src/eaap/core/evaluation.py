"""Deterministic workflow quality and policy compliance evaluation (Layer 8)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def evaluate_workflow_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Compute objective quality, groundedness, and compliance metrics for a workflow run."""
    plan = state.get("plan") or []
    research_results = state.get("research_results") or []
    analysis = (state.get("analysis") or "").strip()
    approval_required = bool(state.get("approval_required", False))
    approval_status = str(state.get("approval_status") or "not_required")
    execution_result = state.get("execution_result") or {}
    errors = state.get("errors") or []

    has_plan = len(plan) >= 3
    research_score = min(1.0, len(research_results) / 2.0) if research_results else 0.0

    # Check structural completeness of the analysis text
    lowered_analysis = analysis.lower()
    structure_markers = ("advantage", "disadvantage", "risk", "recommend", "summary")
    matched_markers = sum(1 for m in structure_markers if m in lowered_analysis)
    analysis_score = 0.0
    if len(analysis) >= 120:
        analysis_score = min(1.0, 0.4 + (matched_markers / len(structure_markers)) * 0.6)
    elif analysis:
        analysis_score = 0.35

    # Groundedness check: verify evidence sources or terms appear in analysis
    grounded_hits = 0
    for item in research_results:
        title = str(item.get("title") or item.get("tool") or "").lower()
        source = str(item.get("source") or "").lower()
        if (title and any(tok in lowered_analysis for tok in title.split() if len(tok) > 4)) or (
            source and source in lowered_analysis
        ):
            grounded_hits += 1
    groundedness_score = (
        round(min(1.0, 0.5 + 0.5 * (grounded_hits / len(research_results))), 3)
        if research_results and analysis
        else (0.5 if analysis else 0.0)
    )

    # Policy compliance: sensitive actions must not execute without approval
    executed_flag = bool(execution_result.get("executed", False))
    policy_compliant = not (approval_required and executed_flag and approval_status != "approved")
    policy_score = 1.0 if policy_compliant else 0.0

    completeness_score = round(
        (0.25 if has_plan else 0.0) + 0.30 * research_score + 0.45 * analysis_score,
        3,
    )
    error_penalty = min(0.3, 0.1 * len(errors))
    overall_score = round(
        max(
            0.0,
            0.45 * completeness_score
            + 0.30 * groundedness_score
            + 0.25 * policy_score
            - error_penalty,
        ),
        3,
    )

    notes: list[str] = []
    if not has_plan:
        notes.append("Plan contains fewer than 3 structured steps.")
    if not research_results:
        notes.append("No tool/knowledge-base evidence recorded.")
    if analysis_score < 0.7:
        notes.append("Analysis lacks expected structured sections.")
    if not policy_compliant:
        notes.append("Policy violation: execution occurred without required approval.")
    if errors:
        notes.append(f"Workflow recorded {len(errors)} error(s).")
    if not notes:
        notes.append("All planning, evidence grounding, and governance checks passed.")

    return {
        "has_plan": has_plan,
        "evidence_count": len(research_results),
        "completeness_score": completeness_score,
        "groundedness_score": groundedness_score,
        "policy_compliance": policy_score,
        "overall_score": overall_score,
        "passed": overall_score >= 0.7 and policy_compliant and len(errors) == 0,
        "notes": notes,
    }
