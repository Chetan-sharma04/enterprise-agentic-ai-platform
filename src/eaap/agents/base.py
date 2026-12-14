"""Shared helpers for agent timing, timeline step recording, and token aggregation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from eaap.llm.base import LLMResponse


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def build_timeline_step(
    *,
    step_id: str,
    agent: str,
    status: str,
    started_at: str,
    duration_ms: float,
    summary: str,
    output: Any = None,
    llm_response: LLMResponse | None = None,
) -> dict[str, Any]:
    """Build a serializable timeline entry matching `ExecutionStep`."""
    tokens = (
        {
            "prompt_tokens": llm_response.prompt_tokens,
            "completion_tokens": llm_response.completion_tokens,
            "total_tokens": llm_response.total_tokens,
        }
        if llm_response is not None
        else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    return {
        "step_id": step_id,
        "agent": agent,
        "status": status,
        "started_at": started_at,
        "ended_at": utc_now_iso(),
        "duration_ms": round(duration_ms, 3),
        "summary": summary,
        "output": output,
        "token_usage": tokens,
    }


def merge_token_usage(
    current: dict[str, int] | None,
    llm_response: LLMResponse | None,
) -> dict[str, int]:
    """Accumulate prompt, completion, and total token counts across agents."""
    base = dict(current or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    if llm_response is None:
        return base
    base["prompt_tokens"] = base.get("prompt_tokens", 0) + llm_response.prompt_tokens
    base["completion_tokens"] = base.get("completion_tokens", 0) + llm_response.completion_tokens
    base["total_tokens"] = base.get("total_tokens", 0) + llm_response.total_tokens
    return base
