"""Streamlit dashboard and conversational control plane for EAAP (Layer 1 — HTTP client only)."""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("EAAP_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

STARTER_PROMPTS: dict[str, str] = {
    ":blue[:material/precision_manufacturing:] Manufacturing RAG pros & cons": (
        "Analyze the advantages and disadvantages of implementing an enterprise RAG system "
        "for a manufacturing company."
    ),
    ":violet[:material/shield:] AI governance & HITL policy": (
        "Evaluate enterprise agentic AI governance risks, tool allowlisting, "
        "and human-in-the-loop approval controls."
    ),
    ":green[:material/calculate:] RAG lookup time & ROI math": (
        "Analyze SOP lookup efficiency improvements and operational risks of adopting "
        "RAG across manufacturing plants."
    ),
    ":orange[:material/history:] Check recent task statuses": (
        "Summarize recent platform workflow execution statuses and readiness."
    ),
}

AGENT_STAGES: list[tuple[str, str, str]] = [
    ("planner", "Planner", ":material/psychology:"),
    ("researcher", "Researcher", ":material/search:"),
    ("analyst", "Analyst", ":material/analytics:"),
    ("approval_gate", "Approval gate", ":material/gavel:"),
    ("executor", "Executor", ":material/bolt:"),
    ("reviewer", "Reviewer", ":material/fact_check:"),
    ("finalizer", "Finalizer", ":material/description:"),
]

STATUS_BADGE_MAP: dict[str, tuple[str, str]] = {
    "completed": ("green", ":material/check_circle:"),
    "approved": ("green", ":material/verified:"),
    "waiting_approval": ("orange", ":material/hourglass_top:"),
    "running": ("blue", ":material/sync:"),
    "rejected": ("red", ":material/cancel:"),
    "failed": ("red", ":material/error:"),
    "skipped": ("gray", ":material/skip_next:"),
    "pending": ("gray", ":material/schedule:"),
}

st.set_page_config(
    page_title="EAAP — Enterprise Agentic AI Platform",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def api_request(
    method: str,
    path: str,
    *,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, tuple[str, bytes, str]] | None = None,
    timeout: float = 90.0,
) -> tuple[bool, Any]:
    """Call FastAPI gateway over HTTP; returns (ok, payload_or_error_message)."""
    url = f"{API_BASE_URL}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(method, url, json=json_payload, files=files)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return False, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json()
    except httpx.ConnectError:
        return (
            False,
            f"Cannot reach FastAPI backend at {API_BASE_URL}. "
            "Start it with: uv run uvicorn eaap.main:app --reload --app-dir src",
        )
    except Exception as exc:
        return False, str(exc)


def _init_session_state() -> None:
    if "conversation_id" not in st.session_state:
        st.session_state["conversation_id"] = f"conv-{uuid.uuid4().hex[:10]}"
    if "active_execution" not in st.session_state:
        st.session_state["active_execution"] = None
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None


def _start_new_conversation() -> None:
    st.session_state["conversation_id"] = f"conv-{uuid.uuid4().hex[:10]}"
    st.session_state["active_execution"] = None
    st.session_state["last_error"] = None


def _load_execution(execution_id: str) -> None:
    ok_detail, detail = api_request("GET", f"/api/v1/agent/{execution_id}")
    if ok_detail:
        st.session_state["active_execution"] = detail
        st.session_state["conversation_id"] = detail["conversation_id"]
        st.session_state["last_error"] = None


def _render_onboarding_guide(kb_docs: list[dict[str, Any]]) -> None:
    with st.container(border=True):
        st.subheader("How EAAP works", icon=":material/hub:")
        st.caption(
            "Ask a business, architecture, or engineering question below. "
            "Five specialist LangGraph agents collaborate, cite local enterprise documents, "
            "and pause for your approval before saving any output."
        )
        with st.grid(3, gap="small"):
            with st.container(border=True, height="stretch"):
                st.markdown("**1. Ask & retrieve**")
                st.caption(
                    "Planner decomposes your request. Researcher searches preloaded enterprise "
                    "knowledge docs and runs safe calculation/data tools."
                )
            with st.container(border=True, height="stretch"):
                st.markdown("**2. Analyze & approve**")
                st.caption(
                    "Analyst produces structured trade-offs and drafts a report, then pauses "
                    "at the Approval Gate so you control file writes."
                )
            with st.container(border=True, height="stretch"):
                st.markdown("**3. Review & audit**")
                st.caption(
                    "Reviewer scores completeness, grounding, and policy compliance while "
                    "SQLite logs every step, token count, and audit event."
                )

        doc_names = ", ".join(f"`{d['filename']}`" for d in kb_docs) or "none detected"
        st.info(
            f"**Do you need to upload a document?** No — **{len(kb_docs)} knowledge file(s)** "
            f"are already loaded ({doc_names}). To test your own `.md` or `.txt` file, attach "
            "it directly in the chat bar below or upload it from **Knowledge base** above.",
            title="Built-in knowledge base ready",
            icon=":material/library_books:",
        )


def _render_pipeline_grid(timeline: list[dict[str, Any]], workflow_status: str) -> None:
    latest_by_agent: dict[str, dict[str, Any]] = {}
    for step in timeline:
        latest_by_agent[str(step.get("agent", ""))] = step

    with st.grid(4, gap="small"):
        for agent_key, label, icon in AGENT_STAGES:
            step = latest_by_agent.get(agent_key)
            step_status = str(step.get("status", "pending")) if step else "pending"
            if (
                step_status == "pending"
                and workflow_status == "awaiting_approval"
                and agent_key == "approval_gate"
            ):
                step_status = "waiting_approval"

            color, status_icon = STATUS_BADGE_MAP.get(step_status, ("gray", ":material/schedule:"))
            latency = f"{float(step.get('duration_ms', 0.0)):.1f} ms" if step else "—"
            summary = str(step.get("summary") or "Queued") if step else "Waiting for prior step"

            with st.container(border=True, height="stretch"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"{icon} **{label}**")
                st.badge(
                    step_status.replace("_", " ").title(),
                    icon=status_icon,
                    color=color,  # type: ignore[arg-type]
                )
                st.caption(f"Latency: {latency}")
                st.caption(summary[:90] + ("..." if len(summary) > 90 else ""))


def _render_approval_gate(execution: dict[str, Any]) -> None:
    proposed = execution.get("proposed_action") or {}
    args = proposed.get("arguments") or {}
    tool_name = str(proposed.get("tool") or "save_report")
    perm_level = str(proposed.get("permission_level") or "write_restricted")
    target_file = str(args.get("filename") or "report.md")

    st.warning(
        f"Executor is requesting permission to invoke `{tool_name}` "
        f"(`{perm_level}`) targeting `data/outputs/{target_file}`.",
        title="Human-in-the-loop approval required",
        icon=":material/gavel:",
    )

    with st.container(border=True):
        with st.expander(
            "Inspect proposed report payload", expanded=True, icon=":material/preview:"
        ):
            st.caption(f"Target filename: `{target_file}`")
            if args.get("content"):
                st.markdown(args["content"])

        c_rev, c_reason = st.columns([1, 2])
        reviewer = c_rev.text_input("Reviewer name", value="chetan-admin", key="hitl_reviewer")
        reason = c_reason.text_input(
            "Audit note",
            value="Verified evidence grounding and safe workspace path.",
            key="hitl_reason",
        )

        with st.container(horizontal=True):
            if st.button(
                "Approve & execute",
                type="primary",
                icon=":material/check_circle:",
                key="hitl_approve_btn",
            ):
                with st.spinner("Resuming checkpointed workflow..."):
                    ok_app, resp = api_request(
                        "POST",
                        f"/api/v1/agent/{execution['execution_id']}/approve",
                        json_payload={"reviewer": reviewer, "reason": reason},
                    )
                if ok_app:
                    st.session_state["active_execution"] = resp
                    st.session_state["last_error"] = None
                    st.rerun()
                else:
                    st.session_state["last_error"] = str(resp)
                    st.rerun()

            if st.button(
                "Reject action",
                icon=":material/cancel:",
                key="hitl_reject_btn",
            ):
                with st.spinner("Recording rejection and finalizing safely..."):
                    ok_rej, resp = api_request(
                        "POST",
                        f"/api/v1/agent/{execution['execution_id']}/reject",
                        json_payload={"reviewer": reviewer, "reason": reason},
                    )
                if ok_rej:
                    st.session_state["active_execution"] = resp
                    st.session_state["last_error"] = None
                    st.rerun()
                else:
                    st.session_state["last_error"] = str(resp)
                    st.rerun()


def _render_analytics_tab(execution: dict[str, Any], exec_list: list[dict[str, Any]]) -> None:
    timeline = execution.get("timeline") or []
    tokens = execution.get("total_tokens") or {}

    col_lat, col_tok = st.columns(2)
    with col_lat, st.container(border=True, height="stretch"):
        st.markdown("**Per-agent execution latency (ms)**")
        if timeline:
            lat_df = pd.DataFrame(
                [
                    {
                        "agent": str(step["agent"]).replace("_", " ").title(),
                        "duration_ms": round(float(step.get("duration_ms", 0.0)), 2),
                    }
                    for step in timeline
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": lat_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "ms"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "agent", "y": "duration_ms"},
                        }
                    ],
                },
                height=260,
                alt="Bar chart showing execution latency in milliseconds for each agent step",
            )
        else:
            st.caption("No latency steps recorded yet.")

    with col_tok, st.container(border=True, height="stretch"):
        st.markdown("**Token usage distribution**")
        prompt_tok = int(tokens.get("prompt_tokens", 0))
        comp_tok = int(tokens.get("completion_tokens", 0))
        if prompt_tok + comp_tok > 0:
            tok_df = pd.DataFrame(
                [
                    {"type": "Prompt tokens", "tokens": prompt_tok},
                    {"type": "Completion tokens", "tokens": comp_tok},
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": tok_df},
                    "series": [
                        {
                            "type": "pie",
                            "radius": ["45%", "72%"],
                            "encode": {"itemName": "type", "value": "tokens"},
                        }
                    ],
                },
                height=260,
                alt=(
                    f"Donut chart comparing {prompt_tok} prompt tokens and "
                    f"{comp_tok} completion tokens"
                ),
            )
        else:
            st.caption("No token usage reported for this run.")

    with st.container(border=True):
        st.markdown("**Recent workflow runs across conversations**")
        if exec_list:
            runs_df = pd.DataFrame(exec_list)
            display_cols = [
                c
                for c in (
                    "execution_id",
                    "status",
                    "provider",
                    "model",
                    "approval_status",
                    "total_duration_ms",
                    "user_query",
                )
                if c in runs_df.columns
            ]
            st.dataframe(
                runs_df[display_cols],
                hide_index=True,
                width="stretch",
                alt="Recent multi-agent workflow executions with status, provider, and duration",
            )
        else:
            st.caption("No prior workflow executions stored yet.")


def _submit_prompt(
    query_text: str,
    *,
    uploaded_file: Any | None,
    provider: str,
    model_override: str,
    require_approval: bool,
) -> None:
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        ok_up, up_resp = api_request(
            "POST",
            "/api/v1/knowledge/upload",
            files={"file": (uploaded_file.name, file_bytes, "text/plain")},
        )
        if not ok_up:
            st.session_state["last_error"] = f"Document upload failed: {up_resp}"
            return
        st.toast(f"Indexed `{up_resp['filename']}` into knowledge base.", icon=":material/check:")

    payload: dict[str, Any] = {
        "query": query_text.strip(),
        "conversation_id": st.session_state["conversation_id"],
        "provider": provider,
        "require_approval": require_approval,
    }
    if model_override.strip():
        payload["model"] = model_override.strip()

    with st.spinner(f"Running 5-agent LangGraph workflow via '{provider}'..."):
        ok_run, run_resp = api_request("POST", "/api/v1/agent/run", json_payload=payload)

    if ok_run:
        st.session_state["active_execution"] = run_resp
        st.session_state["last_error"] = None
    else:
        st.session_state["last_error"] = str(run_resp)


# ---------------------------------------------------------------------------
# Main page script
# ---------------------------------------------------------------------------

ok_health, health_data = api_request("GET", "/health", timeout=5.0)
default_provider = str(health_data.get("default_provider", "mock")) if ok_health else "mock"
providers = (
    list(health_data.get("available_providers") or ["mock", "ollama", "openai"])
    if ok_health
    else ["mock", "ollama", "openai"]
)

_init_session_state()

ok_execs, raw_execs = api_request("GET", "/api/v1/executions?limit=20", timeout=5.0)
exec_list: list[dict[str, Any]] = raw_execs if ok_execs and isinstance(raw_execs, list) else []

ok_kb, raw_kb = api_request("GET", "/api/v1/knowledge", timeout=5.0)
kb_docs: list[dict[str, Any]] = raw_kb if ok_kb and isinstance(raw_kb, list) else []

# Sidebar: global controls and recent executions
with st.sidebar:
    st.markdown("### Control plane")
    if ok_health:
        st.badge(
            f"Gateway online · {default_provider}",
            icon=":material/cloud_done:",
            color="green",
        )
    else:
        st.badge("Backend offline", icon=":material/cloud_off:", color="red")
        st.caption(str(health_data))

    st.button(
        "New conversation",
        icon=":material/edit_square:",
        width="stretch",
        on_click=_start_new_conversation,
    )

    selected_provider = st.segmented_control(
        "LLM provider",
        options=providers,
        default=default_provider if default_provider in providers else providers[0],
        required=True,
        key="selected_provider",
        help="Switch seamlessly between Mock, local Ollama, and OpenAI.",
    )

    model_override = st.text_input(
        "Model override",
        value="",
        placeholder="Default from .env (e.g. gpt-4o-mini)",
        help="Optional model ID overriding the provider default.",
    )

    require_approval = st.toggle(
        "Require human approval gate",
        value=True,
        help="Pause before writing reports so you can approve or reject.",
    )

    st.caption(f"Thread: `{st.session_state['conversation_id']}`")

    if exec_list:
        st.markdown("#### Recent executions")
        with st.container(gap=None):
            for item in exec_list[:8]:
                short_q = str(item.get("user_query", ""))[:32]
                label = f"{item['status']} · {short_q}..."
                st.button(
                    label,
                    type="tertiary",
                    wrap=False,
                    key=f"recent_{item['execution_id']}",
                    on_click=_load_execution,
                    args=(item["execution_id"],),
                )

# Top title toolbar
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Enterprise Agentic AI Platform", icon=":material/hub:", anchor=False)
        st.caption(
            "Local-first LangGraph multi-agent orchestration · FastAPI + SQLite + "
            f"{str(selected_provider).upper()} provider"
        )
    with (
        st.container(horizontal=True, horizontal_alignment="right", width="content"),
        st.popover(f"Knowledge base ({len(kb_docs)})", icon=":material/folder_open:"),
    ):
        st.markdown("**Indexed enterprise documents**")
        st.caption(
            "Researcher automatically searches these files. Upload `.md` or `.txt` files "
            "below to add your own context."
        )
        if kb_docs:
            for doc in kb_docs:
                kb_kb = max(0.1, float(doc["size_bytes"]) / 1024.0)
                st.markdown(f"- `{doc['filename']}` ({kb_kb:.1f} KB)")
        uploaded_kb = st.file_uploader(
            "Upload knowledge document",
            type=["md", "txt"],
            key="kb_popover_uploader",
        )
        if uploaded_kb is not None and st.button(
            "Add to knowledge base",
            type="primary",
            icon=":material/upload_file:",
            key="kb_upload_btn",
        ):
            ok_up, up_res = api_request(
                "POST",
                "/api/v1/knowledge/upload",
                files={"file": (uploaded_kb.name, uploaded_kb.getvalue(), "text/plain")},
            )
            if ok_up:
                st.success(f"Uploaded `{up_res['filename']}`.", icon=":material/check_circle:")
                st.rerun()
            else:
                st.error(str(up_res), title="Upload failed")

if st.session_state.get("last_error"):
    st.error(
        str(st.session_state["last_error"]),
        title="Workflow request failed",
        icon=":material/error:",
    )

# Chat input pinned at bottom (supports optional .md / .txt attachment!)
chat_submission = st.chat_input(
    "Ask a business or architecture question (optionally attach a .md or .txt doc)...",
    accept_file=True,
    file_type=["md", "txt"],
    submit_mode="disable",
    key="eaap_chat_input",
)

active_execution: dict[str, Any] | None = st.session_state.get("active_execution")

# Onboarding + one-click prompt chips when thread has no active run
chosen_starter_prompt: str | None = None
if active_execution is None and not chat_submission:
    _render_onboarding_guide(kb_docs)
    st.markdown("**Try a sample prompt**")
    picked_chip = st.pills(
        "Sample prompts",
        options=list(STARTER_PROMPTS.keys()),
        label_visibility="collapsed",
        key=f"starter_pills_{st.session_state['conversation_id']}",
    )
    if picked_chip:
        chosen_starter_prompt = STARTER_PROMPTS[str(picked_chip)]

# Handle new submission (either typed/attached via chat_input or clicked starter chip)
if chat_submission or chosen_starter_prompt:
    if chat_submission is not None and not isinstance(chat_submission, str):
        raw_text = str(chat_submission.text or "").strip()
        attached = chat_submission.files[0] if chat_submission.files else None
        if not raw_text and attached is not None:
            raw_text = (
                f"Analyze the uploaded document '{attached.name}' and summarize key insights."
            )
    else:
        raw_text = str(chat_submission or chosen_starter_prompt or "").strip()
        attached = None

    if len(raw_text) < 3:
        st.warning(
            "Please enter at least 3 characters for your question.",
            title="Input too short",
            icon=":material/info:",
        )
    else:
        _submit_prompt(
            raw_text,
            uploaded_file=attached,
            provider=str(selected_provider or default_provider),
            model_override=model_override,
            require_approval=require_approval,
        )
        st.rerun()

# Render active execution dashboard
if active_execution is not None:
    status = str(active_execution.get("status", "unknown"))
    tokens = active_execution.get("total_tokens") or {}
    eval_data = active_execution.get("evaluation") or {}
    score = eval_data.get("overall_score")

    # Top KPI row
    with st.grid(4, gap="small"):
        st.metric(
            "Workflow status",
            status.replace("_", " ").title(),
            delta=f"{active_execution.get('provider')} · {active_execution.get('model')}",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Cycle time",
            f"{float(active_execution.get('total_duration_ms', 0.0)):.1f} ms",
            delta=f"{len(active_execution.get('timeline') or [])} stage events",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total tokens",
            f"{int(tokens.get('total_tokens', 0)):,}",
            delta=(
                f"{int(tokens.get('prompt_tokens', 0)):,} in · "
                f"{int(tokens.get('completion_tokens', 0)):,} out"
            ),
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Quality score",
            f"{float(score) * 100:.0f}%" if score is not None else "Pending",
            delta="Policy compliant"
            if eval_data.get("policy_compliance", 1.0) == 1.0
            else "Flagged",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    st.subheader("Agent orchestration pipeline", icon=":material/account_tree:")
    _render_pipeline_grid(active_execution.get("timeline") or [], status)

    if status == "awaiting_approval":
        _render_approval_gate(active_execution)

    tab_chat, tab_analytics, tab_evidence, tab_audit = st.tabs(
        [
            ":material/chat: Response & conversation",
            ":material/bar_chart: Analytics & performance",
            ":material/fact_check: Plan & evidence",
            ":material/verified_user: Governance & audit",
        ]
    )

    with tab_chat:
        ok_conv, conv_data = api_request(
            "GET", f"/api/v1/conversations/{st.session_state['conversation_id']}"
        )
        messages = conv_data.get("messages", []) if ok_conv else []

        current_exec_id = active_execution.get("execution_id")
        prior_messages = [m for m in messages if m.get("execution_id") != current_exec_id]
        for msg in prior_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        with st.chat_message("user"):
            st.markdown(active_execution.get("user_query", ""))

        # Step-by-step trace inside the active assistant card
        with st.chat_message("assistant"):
            timeline = active_execution.get("timeline") or []
            if timeline:
                step_label = (
                    f"Completed {len(timeline)} agent steps "
                    f"({float(active_execution.get('total_duration_ms', 0.0)):.1f} ms)"
                )
                compact_state = "error" if status == "failed" else "complete"
                with st.status(step_label, type="compact", state=compact_state):
                    for step in timeline:
                        s_state = "error" if step["status"] == "failed" else "complete"
                        with st.status(
                            f"{step['agent'].replace('_', ' ').title()} · {step['duration_ms']} ms",
                            type="step",
                            state=s_state,
                        ):
                            st.write(step["summary"])

            if active_execution.get("final_response"):
                st.markdown(active_execution["final_response"])
            elif active_execution.get("analysis"):
                st.caption("Draft analysis prepared (pending human approval to finalize):")
                st.markdown(active_execution["analysis"])

            proposed_content = (
                (active_execution.get("proposed_action") or {}).get("arguments") or {}
            ).get("content")
            proposed_name = (
                (active_execution.get("proposed_action") or {}).get("arguments") or {}
            ).get("filename") or "eaap-report.md"
            if proposed_content:
                st.download_button(
                    "Download report (.md)",
                    data=str(proposed_content),
                    file_name=str(proposed_name),
                    mime="text/markdown",
                    icon=":material/download:",
                )

    with tab_analytics:
        _render_analytics_tab(active_execution, exec_list)

    with tab_evidence:
        col_plan, col_ev = st.columns(2)
        with col_plan, st.container(border=True):
            st.markdown("**Planner task decomposition**")
            for step in active_execution.get("plan") or []:
                tools = ", ".join(step.get("tools") or []) or "none"
                st.markdown(
                    f"- **{step.get('step_id', '')} · {step.get('agent', '').title()}**: "
                    f"{step.get('objective', '')} _(tools: {tools})_"
                )
        with col_ev, st.container(border=True):
            st.markdown("**Researcher tool & knowledge evidence**")
            for item in active_execution.get("research_results") or []:
                with st.expander(f"{item.get('tool', 'source')} — {item.get('title', 'Evidence')}"):
                    st.json(item.get("data"))

    with tab_audit:
        col_eval, col_exec_res = st.columns(2)
        with col_eval, st.container(border=True, height="stretch"):
            st.markdown("**Deterministic workflow evaluation**")
            st.json(eval_data)
        with col_exec_res, st.container(border=True, height="stretch"):
            st.markdown("**Executor authorization result**")
            st.json(active_execution.get("execution_result") or {})

        with st.container(border=True):
            st.markdown("**Security audit trail**")
            audit_events = active_execution.get("audit_events") or []
            if audit_events:
                audit_df = pd.DataFrame(
                    [
                        {
                            "id": ev.get("id"),
                            "event_type": ev.get("event_type"),
                            "actor": ev.get("actor"),
                            "details": str(ev.get("details")),
                            "created_at": ev.get("created_at"),
                        }
                        for ev in audit_events
                    ]
                )
                st.dataframe(
                    audit_df,
                    hide_index=True,
                    width="stretch",
                    alt="Chronological security and lifecycle audit log for this execution",
                )
            else:
                st.caption("No audit events recorded.")
