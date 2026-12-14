"""Streamlit UI for the Enterprise Agentic AI Platform (Layer 1 — HTTP client only)."""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("EAAP_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SAMPLE_PROMPT = (
    "Analyze the advantages and disadvantages of implementing an enterprise RAG system "
    "for a manufacturing company."
)

st.set_page_config(
    page_title="EAAP — Enterprise Agentic AI Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #050811 60%, #03050a 100%);
        color: #e2e8f0;
    }
    .agent-card {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 12px 14px;
        min-height: 92px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
    .agent-card.completed { border-color: #22c55e; }
    .agent-card.waiting_approval { border-color: #f59e0b; }
    .agent-card.failed { border-color: #ef4444; }
    .agent-card.skipped { border-color: #64748b; }
    .agent-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .badge-completed { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
    .badge-waiting_approval { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }
    .badge-failed { background: rgba(239, 68, 68, 0.18); color: #f87171; }
    .badge-skipped { background: rgba(100, 116, 139, 0.22); color: #cbd5e1; }
    .badge-pending { background: rgba(56, 189, 248, 0.16); color: #38bdf8; }
    .metric-tile {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_request(
    method: str,
    path: str,
    *,
    json_payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[bool, Any]:
    """Call FastAPI gateway over HTTP; returns (ok, data_or_error)."""
    url = f"{API_BASE_URL}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(method, url, json=json_payload)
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
            f"Cannot connect to EAAP backend at {API_BASE_URL}. "
            "Start FastAPI with: uv run uvicorn eaap.main:app --reload --app-dir src",
        )
    except Exception as exc:
        return False, str(exc)


def _init_session_state() -> None:
    if "conversation_id" not in st.session_state:
        st.session_state["conversation_id"] = f"conv-{uuid.uuid4().hex[:10]}"
    if "active_execution" not in st.session_state:
        st.session_state["active_execution"] = None
    if "draft_query" not in st.session_state:
        st.session_state["draft_query"] = ""


def _render_pipeline_cards(timeline: list[dict[str, Any]], status: str) -> None:
    expected_agents = [
        ("planner", "Planning Agent"),
        ("researcher", "Research Agent"),
        ("analyst", "Analytic Agent"),
        ("approval_gate", "Approval Gate"),
        ("executor", "Execution Agent"),
        ("reviewer", "Reviewer Agent"),
        ("finalizer", "Reporting Agent"),
    ]
    latest_by_agent: dict[str, dict[str, Any]] = {}
    for step in timeline:
        latest_by_agent[str(step.get("agent", ""))] = step

    cols = st.columns(len(expected_agents))
    for col, (agent_key, label) in zip(cols, expected_agents, strict=True):
        step = latest_by_agent.get(agent_key)
        step_status = str(step.get("status", "pending")) if step else "pending"
        if (
            step_status == "pending"
            and status == "awaiting_approval"
            and agent_key == "approval_gate"
        ):
            step_status = "waiting_approval"
        duration = f"{float(step.get('duration_ms', 0.0)):.1f} ms" if step else "—"
        with col:
            st.markdown(
                f"""
                <div class="agent-card {step_status}">
                    <div style="font-size:0.82rem;font-weight:700;color:#f8fafc;margin-bottom:6px;">
                        {label}
                    </div>
                    <span class="agent-badge badge-{step_status}">
                        {step_status.replace("_", " ")}
                    </span>
                    <div style="font-size:0.75rem;color:#94a3b8;margin-top:8px;">
                        Latency: {duration}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    _init_session_state()

    st.title("Enterprise Agentic AI Platform (EAAP)")
    st.caption(
        "Local-first multi-agent orchestration · FastAPI + LangGraph + SQLite + Pluggable LLMs"
    )

    ok_health, health_data = api_request("GET", "/health", timeout=5.0)
    ok_execs, exec_list = api_request("GET", "/api/v1/executions?limit=20", timeout=5.0)

    # Sidebar controls
    with st.sidebar:
        st.header("Control Plane")
        if ok_health:
            st.success(f"Gateway Online ({health_data.get('default_provider', 'mock')})")
            providers = health_data.get("available_providers") or ["mock", "ollama", "openai"]
        else:
            st.error("Backend Offline")
            st.caption(str(health_data))
            providers = ["mock", "ollama", "openai"]

        selected_provider = st.selectbox(
            "LLM Provider",
            options=providers,
            index=0,
            help=(
                "Switch between deterministic Mock, local Ollama, or OpenAI "
                "without changing workflow logic."
            ),
        )
        custom_model = st.text_input(
            "Model Override (optional)",
            value="",
            placeholder="e.g. qwen2.5:3b or gpt-4o-mini",
        )
        require_approval = st.toggle(
            "Require Human Approval Gate",
            value=True,
            help="Pause workflow before sensitive report persistence (`save_report`).",
        )

        st.divider()
        st.subheader("Conversation")
        st.code(st.session_state["conversation_id"], language=None)
        if st.button("New Conversation", use_container_width=True):
            st.session_state["conversation_id"] = f"conv-{uuid.uuid4().hex[:10]}"
            st.session_state["active_execution"] = None
            st.rerun()

        if ok_execs and isinstance(exec_list, list) and exec_list:
            st.divider()
            st.subheader("Recent Executions")
            for item in exec_list[:8]:
                label = f"{item['status']} · {item['user_query'][:34]}..."
                if st.button(label, key=f"hist_{item['execution_id']}", use_container_width=True):
                    ok_detail, detail = api_request("GET", f"/api/v1/agent/{item['execution_id']}")
                    if ok_detail:
                        st.session_state["active_execution"] = detail
                        st.session_state["conversation_id"] = detail["conversation_id"]
                        st.rerun()

    # Main Prompt & Quick Action Area
    col_prompt, col_sample = st.columns([5, 1.4])
    with col_sample:
        st.write("")
        st.write("")
        if st.button("Load Manufacturing RAG Sample", use_container_width=True):
            st.session_state["draft_query"] = SAMPLE_PROMPT

    with col_prompt:
        user_query = st.text_area(
            "Submit an Enterprise Request",
            value=st.session_state.get("draft_query", ""),
            height=90,
            placeholder="Ask a business or technical analysis question...",
        )

    run_col, refresh_col, _ = st.columns([1.5, 1.5, 5])
    with run_col:
        run_clicked = st.button("Run Agent Workflow", type="primary", use_container_width=True)
    with refresh_col:
        if st.session_state.get("active_execution") and st.button(
            "Refresh Status", use_container_width=True
        ):
            exec_id = st.session_state["active_execution"]["execution_id"]
            ok_ref, ref_data = api_request("GET", f"/api/v1/agent/{exec_id}")
            if ok_ref:
                st.session_state["active_execution"] = ref_data
                st.rerun()

    if run_clicked:
        if not user_query.strip():
            st.warning("Please enter a prompt before running the workflow.")
        else:
            st.session_state["draft_query"] = user_query
            payload: dict[str, Any] = {
                "query": user_query.strip(),
                "conversation_id": st.session_state["conversation_id"],
                "provider": selected_provider,
                "require_approval": require_approval,
            }
            if custom_model.strip():
                payload["model"] = custom_model.strip()

            with st.spinner(f"Executing LangGraph workflow via '{selected_provider}'..."):
                ok_run, run_resp = api_request("POST", "/api/v1/agent/run", json_payload=payload)
            if ok_run:
                st.session_state["active_execution"] = run_resp
                st.rerun()
            else:
                st.error(str(run_resp))

    # Active Execution View
    execution = st.session_state.get("active_execution")
    if execution:
        st.divider()
        status = str(execution.get("status", "unknown"))
        st.subheader(f"Workflow Orchestration · `{execution['execution_id']}`")
        _render_pipeline_cards(execution.get("timeline") or [], status)

        st.write("")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", status.replace("_", " ").upper())
        m2.metric("Cycle Time", f"{float(execution.get('total_duration_ms', 0.0)):.1f} ms")
        tokens = execution.get("total_tokens") or {}
        m3.metric("Total Tokens", int(tokens.get("total_tokens", 0)))
        eval_data = execution.get("evaluation") or {}
        score = eval_data.get("overall_score")
        m4.metric("Quality Score", f"{float(score) * 100:.0f}%" if score is not None else "Pending")

        # Human-in-the-Loop Approval Gate Controls
        if status == "awaiting_approval":
            proposed = execution.get("proposed_action") or {}
            args = proposed.get("arguments") or {}
            tool_name = proposed.get("tool", "save_report")
            perm_level = proposed.get("permission_level", "write_restricted")
            st.warning(
                f"**Human-in-the-Loop Approval Required** — Executor wants to invoke "
                f"`{tool_name}` (`{perm_level}`)."
            )
            with st.expander("Inspect Proposed Action Payload", expanded=True):
                st.write(f"**Summary:** {proposed.get('summary', 'Persist report artifact')}")
                st.write(f"**Target Filename:** `{args.get('filename', 'n/a')}`")
                if args.get("content"):
                    st.markdown(args["content"])

            c_rev, c_reason = st.columns([1, 2])
            reviewer_name = c_rev.text_input("Reviewer", value="chetan-admin")
            decision_reason = c_reason.text_input(
                "Audit Reason",
                value="Verified grounded evidence and safe workspace output path.",
            )
            b_approve, b_reject, _ = st.columns([1.4, 1.4, 4])
            if b_approve.button("Approve & Execute", type="primary", use_container_width=True):
                ok_app, app_resp = api_request(
                    "POST",
                    f"/api/v1/agent/{execution['execution_id']}/approve",
                    json_payload={"reviewer": reviewer_name, "reason": decision_reason},
                )
                if ok_app:
                    st.session_state["active_execution"] = app_resp
                    st.rerun()
                else:
                    st.error(str(app_resp))

            if b_reject.button("Reject Action", use_container_width=True):
                ok_rej, rej_resp = api_request(
                    "POST",
                    f"/api/v1/agent/{execution['execution_id']}/reject",
                    json_payload={"reviewer": reviewer_name, "reason": decision_reason},
                )
                if ok_rej:
                    st.session_state["active_execution"] = rej_resp
                    st.rerun()
                else:
                    st.error(str(rej_resp))

        # Detailed Tabs
        tab_resp, tab_timeline, tab_evidence, tab_audit = st.tabs(
            [
                "Final Response & Analysis",
                "Execution Timeline",
                "Plan & Evidence",
                "Audit Logs & Eval",
            ]
        )

        with tab_resp:
            if execution.get("final_response"):
                st.markdown(execution["final_response"])
            elif execution.get("analysis"):
                st.info("Draft analysis ready (awaiting approval before finalizing execution):")
                st.markdown(execution["analysis"])
            if execution.get("execution_result"):
                st.subheader("Executor Outcome")
                st.json(execution["execution_result"])
            if execution.get("errors"):
                st.error(f"Errors: {execution['errors']}")

        with tab_timeline:
            for step in execution.get("timeline") or []:
                title = (
                    f"{step['agent'].upper()} — {step['status']} "
                    f"({step['duration_ms']} ms) · {step['summary']}"
                )
                with st.expander(title):
                    st.json(step)

        with tab_evidence:
            col_p, col_r = st.columns(2)
            with col_p:
                st.subheader("Planner Task Plan")
                st.json(execution.get("plan") or [])
            with col_r:
                st.subheader("Researcher Tool Evidence")
                st.json(execution.get("research_results") or [])

        with tab_audit:
            st.subheader("Evaluation Metrics")
            st.json(execution.get("evaluation") or {})
            st.subheader("Structured Security Audit Trail")
            st.json(execution.get("audit_events") or [])

    # Conversation History & Platform Analytics Footer
    st.divider()
    col_hist, col_metrics = st.columns(2)
    with col_hist:
        st.subheader("Conversation Thread History")
        ok_conv, conv_data = api_request(
            "GET", f"/api/v1/conversations/{st.session_state['conversation_id']}"
        )
        if ok_conv and conv_data.get("messages"):
            for msg in conv_data["messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
        else:
            st.caption("No persisted turns in this conversation yet.")

    with col_metrics:
        st.subheader("Platform Completion Analytics")
        if ok_execs and isinstance(exec_list, list) and exec_list:
            total_runs = len(exec_list)
            completed_runs = sum(1 for e in exec_list if e["status"] == "completed")
            avg_ms = sum(float(e.get("total_duration_ms", 0.0)) for e in exec_list) / total_runs
            c1, c2, c3 = st.columns(3)
            c1.metric("Tracked Runs", total_runs)
            c2.metric("Completed", completed_runs)
            c3.metric("Avg Cycle Time", f"{avg_ms:.1f} ms")
            st.dataframe(exec_list, use_container_width=True, hide_index=True)
        else:
            st.caption("Run a workflow to populate completion analytics.")


if __name__ == "__main__":
    main()
