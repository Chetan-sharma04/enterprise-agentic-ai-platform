"""EAAP Architect Command Center — Streamlit UI (Layer 1, HTTP client only)."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("EAAP_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

UPLOAD_FILE_TYPES: list[str] = [
    "pdf",
    "docx",
    "doc",
    "md",
    "markdown",
    "txt",
    "csv",
    "tsv",
    "json",
    "yaml",
    "yml",
    "rst",
    "log",
]

BENCHMARK_PROMPTS: dict[str, str] = {
    ":blue[:material/precision_manufacturing:] Manufacturing RAG Analysis": (
        "Analyze the advantages and disadvantages of implementing an enterprise RAG system "
        "for a manufacturing company."
    ),
    ":violet[:material/shield:] AI Governance & HITL Controls": (
        "Evaluate enterprise agentic AI governance risks, tool allowlisting, "
        "and human-in-the-loop approval controls."
    ),
    ":green[:material/calculate:] SOP Lookup ROI Math": (
        "Analyze SOP lookup efficiency improvements and operational risks of adopting "
        "RAG across manufacturing plants."
    ),
    ":orange[:material/monitoring:] Platform Execution Summary": (
        "Summarize recent platform workflow execution statuses and readiness."
    ),
}

STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "completed": ("#10B981", "green", ":material/check_circle:"),
    "approved": ("#10B981", "green", ":material/verified:"),
    "waiting_approval": ("#F59E0B", "orange", ":material/hourglass_top:"),
    "running": ("#38BDF8", "blue", ":material/sync:"),
    "rejected": ("#EF4444", "red", ":material/cancel:"),
    "failed": ("#EF4444", "red", ":material/error:"),
    "skipped": ("#64748B", "gray", ":material/skip_next:"),
    "pending": ("#475569", "gray", ":material/schedule:"),
}

TOPOLOGY_POSITIONS: list[tuple[str, str, int, int]] = [
    ("planner", "Planner", 60, 120),
    ("researcher", "Researcher", 210, 45),
    ("analyst", "Analyst", 210, 195),
    ("approval_gate", "Approval Gate", 370, 120),
    ("executor", "Executor", 530, 45),
    ("reviewer", "Reviewer", 530, 195),
    ("finalizer", "Finalizer", 690, 120),
]

st.set_page_config(
    page_title="EAAP · Orchestration Command Center",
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
    """Call FastAPI gateway over HTTP; returns (ok, payload_or_error)."""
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
            f"FastAPI backend offline at {API_BASE_URL}. "
            "Run: uv run uvicorn eaap.main:app --reload --app-dir src",
        )
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_exported_report(execution_id: str, fmt: str, status_key: str) -> bytes | None:
    """Fetch formatted PDF or Word (.docx) bytes from the FastAPI export endpoint."""
    del status_key  # cache invalidation key when execution transitions state
    url = f"{API_BASE_URL}/api/v1/agent/{execution_id}/export?format={fmt}"
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url)
        if resp.status_code == 200:
            return resp.content
    except Exception:
        return None
    return None


def _init_session_state() -> None:
    if "conversation_id" not in st.session_state:
        st.session_state["conversation_id"] = f"conv-{uuid.uuid4().hex[:10]}"
    if "active_execution" not in st.session_state:
        st.session_state["active_execution"] = None
    if "last_error" not in st.session_state:
        st.session_state["last_error"] = None


def _new_conversation() -> None:
    st.session_state["conversation_id"] = f"conv-{uuid.uuid4().hex[:10]}"
    st.session_state["active_execution"] = None
    st.session_state["last_error"] = None


def _load_execution(execution_id: str) -> None:
    ok_detail, detail = api_request("GET", f"/api/v1/agent/{execution_id}")
    if ok_detail:
        st.session_state["active_execution"] = detail
        st.session_state["conversation_id"] = detail["conversation_id"]
        st.session_state["last_error"] = None


@st.dialog("Architecture blueprint", width="large")
def _show_architecture_dialog(tools: list[dict[str, Any]]) -> None:
    st.caption(
        "Eight-layer local-first multi-agent architecture separating Streamlit UI, "
        "FastAPI gateway, LangGraph state machine, pluggable LLM providers, allowlisted tools, "
        "and SQLite checkpointing."
    )
    st.mermaid_chart(
        """
        flowchart LR
            UI["Streamlit UI"] --> API["FastAPI Gateway"]
            API --> P["Planner"]
            P --> R["Researcher"]
            R --> A["Analyst"]
            A --> G{"Approval Gate"}
            G -- "approved" --> E["Executor"]
            G -- "rejected" --> V["Reviewer"]
            E --> V
            V -- "retry" --> P
            V -- "pass" --> F["Finalizer"]
            R -.-> T["Allowlisted Tool Registry"]
            F -.-> DB[("SQLite State & Checkpoints")]
        """,
        alt="LangGraph multi-agent orchestration architecture diagram",
    )
    if tools:
        st.markdown("**Allowlisted MCP-Aligned Tools**")
        tool_df = pd.DataFrame(
            [
                {
                    "tool": t["name"],
                    "permission": t["permission_level"],
                    "approval_required": t["requires_approval"],
                    "timeout_s": t["timeout_seconds"],
                    "description": t["description"],
                }
                for t in tools
            ]
        )
        st.dataframe(
            tool_df,
            hide_index=True,
            width="stretch",
            alt="Registered enterprise tools with permission tiers and approval policies",
        )


@st.dialog("Enterprise knowledge base", width="medium")
def _show_knowledge_dialog(kb_docs: list[dict[str, Any]]) -> None:
    st.caption(
        "Built-in docs live in `data/knowledge_base/`. Your uploaded files are saved locally in "
        "`data/uploads/` (gitignored — never pushed to GitHub)."
    )
    if kb_docs:
        kb_df = pd.DataFrame(
            [
                {
                    "filename": d["filename"],
                    "source": d.get("source_type", "built-in"),
                    "format": d["extension"],
                    "size_kb": round(max(0.1, float(d["size_bytes"]) / 1024.0), 2),
                }
                for d in kb_docs
            ]
        )
        st.dataframe(
            kb_df,
            hide_index=True,
            width="stretch",
            alt="Indexed local knowledge base documents",
        )
    uploaded_files = st.file_uploader(
        "Upload PDF, Word (.docx/.doc), Markdown, text, CSV, or JSON",
        type=UPLOAD_FILE_TYPES,
        accept_multiple_files=True,
        key="kb_dialog_uploader",
    )
    if uploaded_files and st.button(
        f"Index {len(uploaded_files)} file(s)",
        type="primary",
        icon=":material/upload_file:",
        key="kb_dialog_submit",
    ):
        indexed_names: list[str] = []
        for up_file in uploaded_files:
            ok_up, up_res = api_request(
                "POST",
                "/api/v1/knowledge/upload",
                files={"file": (up_file.name, up_file.getvalue(), "application/octet-stream")},
            )
            if not ok_up:
                st.error(f"{up_file.name}: {up_res}", title="Upload failed")
                return
            indexed_names.append(str(up_res["filename"]))
        st.success(
            f"Indexed: {', '.join(f'`{n}`' for n in indexed_names)}",
            icon=":material/check_circle:",
        )
        st.rerun()


def _build_topology_chart(
    timeline: list[dict[str, Any]],
    workflow_status: str,
    *,
    active_agent: str | None = None,
) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    for step in timeline:
        latest[str(step.get("agent", ""))] = step

    nodes: list[dict[str, Any]] = []
    for key, label, x, y in TOPOLOGY_POSITIONS:
        step = latest.get(key)
        is_active = active_agent == key
        if is_active:
            node_status = "running"
            latency_str = "WORKING..."
            summary = "Currently processing..."
        else:
            node_status = str(step.get("status", "pending")) if step else "pending"
            if (
                node_status == "pending"
                and workflow_status == "awaiting_approval"
                and key == "approval_gate"
            ):
                node_status = "waiting_approval"
            latency_str = f"{float(step.get('duration_ms', 0.0)):.1f} ms" if step else "idle"
            summary = str(step.get("summary") or "Awaiting execution") if step else "Idle"

        color_hex, _, _ = STATUS_STYLE.get(node_status, ("#475569", "gray", ":material/schedule:"))

        nodes.append(
            {
                "name": label,
                "x": x,
                "y": y,
                "value": f"{node_status.replace('_', ' ').upper()} · {latency_str} · {summary}",
                "symbolSize": 64
                if is_active
                else (56 if node_status == "waiting_approval" else 48),
                "itemStyle": {
                    "color": "#0F172A" if is_active else "#111827",
                    "borderColor": color_hex,
                    "borderWidth": 4 if is_active else 3,
                },
                "label": {
                    "show": True,
                    "position": "bottom",
                    "color": "#38BDF8" if is_active else "#F1F5F9",
                    "fontWeight": 700 if is_active else 600,
                    "formatter": f"{label}\n[{latency_str}]",
                },
            }
        )

    links: list[dict[str, Any]] = [
        {"source": "Planner", "target": "Researcher"},
        {"source": "Researcher", "target": "Analyst"},
        {"source": "Analyst", "target": "Approval Gate"},
        {"source": "Approval Gate", "target": "Executor"},
        {
            "source": "Approval Gate",
            "target": "Reviewer",
            "lineStyle": {"type": "dashed", "curveness": 0.25, "color": "#F59E0B"},
        },
        {"source": "Executor", "target": "Reviewer"},
        {"source": "Reviewer", "target": "Finalizer"},
        {
            "source": "Reviewer",
            "target": "Planner",
            "lineStyle": {"type": "dashed", "curveness": 0.35, "color": "#818CF8"},
        },
    ]

    return {
        "tooltip": {"trigger": "item", "formatter": "{b}<br/>{c}"},
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": False,
                "edgeSymbol": ["circle", "arrow"],
                "edgeSymbolSize": [4, 9],
                "lineStyle": {"color": "#38BDF8", "width": 2, "opacity": 0.85, "curveness": 0.08},
                "data": nodes,
                "links": links,
            }
        ],
    }


def _draw_badge_slot(
    badge_slot: Any,
    wf_status: str,
    *,
    active_agent: str | None = None,
) -> None:
    with badge_slot:
        if active_agent:
            agent_name = active_agent.replace("_", " ").title()
            st.badge(
                f"Active · {agent_name}",
                icon=":material/sync:",
                color="blue",
            )
        elif wf_status != "idle":
            _, badge_col, badge_icon = STATUS_STYLE.get(
                wf_status, ("#475569", "gray", ":material/schedule:")
            )
            st.badge(
                wf_status.replace("_", " ").title(),
                icon=badge_icon,
                color=badge_col,  # type: ignore[arg-type]
            )
        else:
            st.badge("Standby", icon=":material/radio_button_checked:", color="blue")


def _draw_logs_slot(
    logs_slot: Any,
    timeline: list[dict[str, Any]],
    exec_list: list[dict[str, Any]],
    *,
    active_agent: str | None = None,
    active_message: str = "",
) -> None:
    with logs_slot.container(height=300, border=False):
        if active_agent or timeline:
            for step in timeline:
                s_status = str(step.get("status", "pending"))
                _, badge_col, badge_icon = STATUS_STYLE.get(
                    s_status, ("#475569", "gray", ":material/schedule:")
                )
                agent_lbl = str(step.get("agent", "")).replace("_", " ").title()
                dur = float(step.get("duration_ms", 0.0))
                st.markdown(
                    f":{badge_col}-badge[{badge_icon} {agent_lbl}] `{dur:.1f} ms` — "
                    f"{step.get('summary', '')}"
                )
            if active_agent:
                agent_lbl = active_agent.replace("_", " ").title()
                st.markdown(
                    f":blue-badge[:material/sync: {agent_lbl} RUNNING] — "
                    f"{active_message or 'Processing...'}"
                )
        elif exec_list:
            for item in exec_list[:8]:
                st_val = str(item.get("status", "completed"))
                _, badge_col, badge_icon = STATUS_STYLE.get(
                    st_val, ("#475569", "gray", ":material/schedule:")
                )
                dur = float(item.get("total_duration_ms", 0.0))
                st.markdown(
                    f":{badge_col}-badge[{badge_icon} {st_val}] `{item['execution_id']}` "
                    f"· `{dur:.1f} ms` — {str(item.get('user_query', ''))[:55]}"
                )
        else:
            st.caption("No workflow events recorded yet. Select a benchmark prompt below.")


def _render_topology_and_logs(
    active_execution: dict[str, Any] | None,
    exec_list: list[dict[str, Any]],
) -> tuple[Any, Any, Any]:
    col_topo, col_logs = st.columns([1.85, 1.0], gap="medium")

    timeline = (active_execution or {}).get("timeline") or []
    wf_status = str((active_execution or {}).get("status") or "idle")
    topo_key = f"topo_{(active_execution or {}).get('execution_id', 'idle')}"

    with col_topo, st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**LangGraph orchestration topology**")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                badge_slot = st.empty()
                _draw_badge_slot(badge_slot, wf_status)

        topo_slot = st.empty()
        topo_slot.echarts_chart(
            _build_topology_chart(timeline, wf_status),
            height=300,
            key=topo_key,
            alt=(
                "Interactive LangGraph topology diagram connecting Planner, Researcher, "
                "Analyst, Approval Gate, Executor, Reviewer, and Finalizer"
            ),
        )

    with col_logs, st.container(border=True, height="stretch"):
        st.markdown("**Live telemetry & audit stream**")
        logs_slot = st.empty()
        _draw_logs_slot(logs_slot, timeline, exec_list)

    return topo_slot, logs_slot, badge_slot


def _stream_workflow_events(
    path: str,
    *,
    json_payload: dict[str, Any],
    topo_slot: Any,
    logs_slot: Any,
    badge_slot: Any,
    activity_slot: Any,
    exec_list: list[dict[str, Any]],
    initial_timeline: list[dict[str, Any]] | None = None,
) -> bool:
    """Stream SSE per-agent updates so the UI highlights the exact agent currently running."""
    url = f"{API_BASE_URL}{path}"
    live_timeline = list(initial_timeline or [])
    current_step_ui: Any = None
    active_agent: str | None = None
    completed_ok = False

    with activity_slot.container():
        thinking = st.status(
            ":shimmer[Initializing multi-agent orchestration...]",
            type="compact",
            expanded=True,
        )

        try:
            with (
                httpx.Client(timeout=180.0) as client,
                client.stream("POST", url, json=json_payload) as resp,
            ):
                if resp.status_code >= 400:
                    st.session_state["last_error"] = (
                        f"HTTP {resp.status_code}: {resp.read().decode()}"
                    )
                    thinking.update(label="Workflow failed", state="error")
                    return False

                for raw_line in resp.iter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    event = json.loads(raw_line[5:].strip())
                    ev_type = event.get("type")

                    if ev_type == "stage_started":
                        active_agent = str(event.get("agent") or "planner")
                        msg = str(event.get("message") or f"{active_agent.title()} is working...")
                        thinking.update(label=f":shimmer[{msg}]", state="running")
                        current_step_ui = thinking.status(
                            f":shimmer[{msg}]",
                            type="step",
                            state="running",
                        )
                        _draw_badge_slot(badge_slot, "running", active_agent=active_agent)
                        _draw_logs_slot(
                            logs_slot,
                            live_timeline,
                            exec_list,
                            active_agent=active_agent,
                            active_message=msg,
                        )
                        topo_slot.echarts_chart(
                            _build_topology_chart(
                                live_timeline, "running", active_agent=active_agent
                            ),
                            height=300,
                            alt="Live agent topology highlighting active agent",
                        )

                    elif ev_type == "stage_completed":
                        agent_done = str(event.get("agent") or "")
                        step = event.get("step")
                        if isinstance(step, dict):
                            live_timeline.append(step)
                            dur = float(step.get("duration_ms", 0.0))
                            summary = str(step.get("summary") or "Completed")
                            done_label = (
                                f"{agent_done.replace('_', ' ').title()} · {dur:.1f} ms — {summary}"
                            )
                        else:
                            done_label = f"{agent_done.replace('_', ' ').title()} completed"

                        if current_step_ui is not None:
                            current_step_ui.update(label=done_label, state="complete")

                        next_agent = event.get("next_agent")
                        next_msg = str(event.get("next_message") or "")
                        active_agent = str(next_agent) if next_agent else None

                        if active_agent:
                            thinking.update(label=f":shimmer[{next_msg}]", state="running")
                            current_step_ui = thinking.status(
                                f":shimmer[{next_msg}]",
                                type="step",
                                state="running",
                            )
                        _draw_badge_slot(badge_slot, "running", active_agent=active_agent)
                        _draw_logs_slot(
                            logs_slot,
                            live_timeline,
                            exec_list,
                            active_agent=active_agent,
                            active_message=next_msg,
                        )
                        topo_slot.echarts_chart(
                            _build_topology_chart(
                                live_timeline, "running", active_agent=active_agent
                            ),
                            height=300,
                            alt="Live agent topology highlighting active agent",
                        )

                    elif ev_type == "complete":
                        st.session_state["active_execution"] = event["execution"]
                        st.session_state["last_error"] = None
                        thinking.update(label="Orchestration stage complete", state="complete")
                        completed_ok = True

                    elif ev_type == "error":
                        st.session_state["last_error"] = str(event.get("detail") or "Stream error")
                        thinking.update(label="Workflow error", state="error")
                        return False

        except httpx.ConnectError:
            st.session_state["last_error"] = (
                f"FastAPI backend offline at {API_BASE_URL}. "
                "Run: uv run uvicorn eaap.main:app --reload --app-dir src"
            )
            thinking.update(label="Backend offline", state="error")
            return False
        except Exception as exc:
            st.session_state["last_error"] = str(exc)
            thinking.update(label="Stream interrupted", state="error")
            return False

    return completed_ok


def _render_approval_gate(
    execution: dict[str, Any],
    *,
    topo_slot: Any,
    logs_slot: Any,
    badge_slot: Any,
    activity_slot: Any,
    exec_list: list[dict[str, Any]],
) -> None:
    proposed = execution.get("proposed_action") or {}
    args = proposed.get("arguments") or {}
    tool_name = str(proposed.get("tool") or "save_report")
    perm_level = str(proposed.get("permission_level") or "write_restricted")
    target_file = str(args.get("filename") or "report.md")

    st.warning(
        f"Paused at checkpoint before executing `{tool_name}` (`{perm_level}`) "
        f"-> `data/outputs/{target_file}`.",
        title="Human-in-the-loop approval required",
        icon=":material/gavel:",
    )

    with st.container(border=True):
        with st.expander(
            f"Inspect proposed artifact (`{target_file}`)",
            expanded=False,
            icon=":material/preview:",
        ):
            if args.get("content"):
                st.markdown(args["content"])

        c_rev, c_reason = st.columns([1, 2])
        reviewer = c_rev.text_input("Reviewer", value="chetan-architect", key="hitl_reviewer")
        reason = c_reason.text_input(
            "Audit rationale",
            value="Verified evidence citations and workspace path confinement.",
            key="hitl_reason",
        )

        with st.container(horizontal=True):
            if st.button(
                "Approve & execute",
                type="primary",
                icon=":material/check_circle:",
                key="hitl_approve_btn",
            ):
                ok_stream = _stream_workflow_events(
                    f"/api/v1/agent/{execution['execution_id']}/approve/stream",
                    json_payload={"reviewer": reviewer, "reason": reason},
                    topo_slot=topo_slot,
                    logs_slot=logs_slot,
                    badge_slot=badge_slot,
                    activity_slot=activity_slot,
                    exec_list=exec_list,
                    initial_timeline=execution.get("timeline") or [],
                )
                if ok_stream:
                    st.rerun()

            if st.button(
                "Reject action",
                icon=":material/cancel:",
                key="hitl_reject_btn",
            ):
                ok_stream = _stream_workflow_events(
                    f"/api/v1/agent/{execution['execution_id']}/reject/stream",
                    json_payload={"reviewer": reviewer, "reason": reason},
                    topo_slot=topo_slot,
                    logs_slot=logs_slot,
                    badge_slot=badge_slot,
                    activity_slot=activity_slot,
                    exec_list=exec_list,
                    initial_timeline=execution.get("timeline") or [],
                )
                if ok_stream:
                    st.rerun()


def _render_analytics_tab(
    active_execution: dict[str, Any] | None,
    exec_list: list[dict[str, Any]],
) -> None:
    timeline = (active_execution or {}).get("timeline") or []
    tokens = (active_execution or {}).get("total_tokens") or {}

    col_lat, col_tok = st.columns(2, gap="medium")
    with col_lat, st.container(border=True, height="stretch"):
        st.markdown("**Stage latency profile (ms)**")
        if timeline:
            lat_df = pd.DataFrame(
                [
                    {
                        "stage": str(step["agent"]).replace("_", " ").title(),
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
                    "series": [{"type": "bar", "encode": {"x": "stage", "y": "duration_ms"}}],
                },
                height=250,
                alt="Bar chart showing execution latency in milliseconds across agent stages",
            )
        elif exec_list:
            hist_df = pd.DataFrame(
                [
                    {
                        "run": str(r["execution_id"])[-6:],
                        "duration_ms": round(float(r.get("total_duration_ms", 0.0)), 2),
                    }
                    for r in reversed(exec_list[:10])
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": hist_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "ms"},
                    "series": [{"type": "line", "encode": {"x": "run", "y": "duration_ms"}}],
                },
                height=250,
                alt="Line chart of workflow cycle times across recent runs",
            )
        else:
            st.caption("Run a workflow to inspect per-stage latency telemetry.")

    with col_tok, st.container(border=True, height="stretch"):
        st.markdown("**Token utilization**")
        prompt_tok = int(tokens.get("prompt_tokens", 0))
        comp_tok = int(tokens.get("completion_tokens", 0))
        if prompt_tok + comp_tok > 0:
            tok_df = pd.DataFrame(
                [
                    {"bucket": "Prompt", "tokens": prompt_tok},
                    {"bucket": "Completion", "tokens": comp_tok},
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
                            "encode": {"itemName": "bucket", "value": "tokens"},
                        }
                    ],
                },
                height=250,
                alt=(
                    f"Donut chart showing {prompt_tok} prompt tokens and "
                    f"{comp_tok} completion tokens"
                ),
            )
        else:
            st.caption("Token distribution populates after an active workflow run.")

    with st.container(border=True):
        st.markdown("**Execution ledger**")
        if exec_list:
            runs_df = pd.DataFrame(exec_list)
            cols = [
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
                runs_df[cols],
                hide_index=True,
                width="stretch",
                alt="Ledger of recent multi-agent executions",
            )
        else:
            st.caption("No executions persisted yet.")


def _submit_prompt(
    query_text: str,
    *,
    uploaded_files: list[Any] | None,
    provider: str,
    model_override: str,
    require_approval: bool,
    topo_slot: Any,
    logs_slot: Any,
    badge_slot: Any,
    activity_slot: Any,
    exec_list: list[dict[str, Any]],
) -> bool:
    for up_file in uploaded_files or []:
        ok_up, up_resp = api_request(
            "POST",
            "/api/v1/knowledge/upload",
            files={"file": (up_file.name, up_file.getvalue(), "application/octet-stream")},
        )
        if not ok_up:
            st.session_state["last_error"] = f"Upload failed ({up_file.name}): {up_resp}"
            return False
        st.toast(f"Indexed `{up_resp['filename']}`", icon=":material/check:")

    payload: dict[str, Any] = {
        "query": query_text.strip(),
        "conversation_id": st.session_state["conversation_id"],
        "provider": provider,
        "require_approval": require_approval,
    }
    if model_override.strip():
        payload["model"] = model_override.strip()

    return _stream_workflow_events(
        "/api/v1/agent/run/stream",
        json_payload=payload,
        topo_slot=topo_slot,
        logs_slot=logs_slot,
        badge_slot=badge_slot,
        activity_slot=activity_slot,
        exec_list=exec_list,
    )


# ---------------------------------------------------------------------------
# Main page execution
# ---------------------------------------------------------------------------

ok_health, health_data = api_request("GET", "/health", timeout=5.0)
default_provider = str(health_data.get("default_provider", "mock")) if ok_health else "mock"
providers = (
    list(health_data.get("available_providers") or ["mock", "ollama", "openai"])
    if ok_health
    else ["mock", "ollama", "openai"]
)

_init_session_state()

ok_execs, raw_execs = api_request("GET", "/api/v1/executions?limit=25", timeout=5.0)
exec_list: list[dict[str, Any]] = raw_execs if ok_execs and isinstance(raw_execs, list) else []

ok_kb, raw_kb = api_request("GET", "/api/v1/knowledge", timeout=5.0)
kb_docs: list[dict[str, Any]] = raw_kb if ok_kb and isinstance(raw_kb, list) else []

ok_tools, raw_tools = api_request("GET", "/api/v1/tools", timeout=5.0)
tool_list: list[dict[str, Any]] = raw_tools if ok_tools and isinstance(raw_tools, list) else []

# Sidebar: clean global control plane
with st.sidebar:
    st.markdown("### Control plane")
    if ok_health:
        st.badge(
            f"Gateway online · {default_provider.upper()}",
            icon=":material/cloud_done:",
            color="green",
        )
    else:
        st.badge("Gateway offline", icon=":material/cloud_off:", color="red")

    st.button(
        "New thread",
        icon=":material/edit_square:",
        width="stretch",
        on_click=_new_conversation,
    )

    selected_provider = st.segmented_control(
        "LLM provider",
        options=providers,
        default=default_provider if default_provider in providers else providers[0],
        required=True,
        key="selected_provider",
        help="Provider-independent runtime routing via LLMProviderFactory.",
    )

    model_override = st.text_input(
        "Model override",
        value="",
        placeholder="Default from .env",
    )

    require_approval = st.toggle(
        "Human approval gate (HITL)",
        value=True,
        help="Pause before `save_report` execution.",
    )

    st.caption(f"Thread `{st.session_state['conversation_id']}`")

    if exec_list:
        st.markdown("#### Recent executions")
        with st.container(gap=None):
            for item in exec_list[:10]:
                short_q = str(item.get("user_query", ""))[:30]
                st.button(
                    f"{item['status']} · {short_q}...",
                    type="tertiary",
                    wrap=False,
                    key=f"hist_{item['execution_id']}",
                    on_click=_load_execution,
                    args=(item["execution_id"],),
                )

# Top Command Bar
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("EAAP · Orchestration Command Center", icon=":material/hub:", anchor=False)
        st.caption(
            f"LangGraph StateGraph · FastAPI Gateway · SQLite Checkpointer · "
            f"{len(tool_list)} Tools · {len(kb_docs)} KB Docs"
        )
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        if st.button("Architecture", icon=":material/schema:", key="open_arch_btn"):
            _show_architecture_dialog(tool_list)
        if st.button(
            f"Knowledge base ({len(kb_docs)})",
            icon=":material/database:",
            key="open_kb_btn",
        ):
            _show_knowledge_dialog(kb_docs)

if st.session_state.get("last_error"):
    st.error(
        str(st.session_state["last_error"]),
        title="Gateway request failed",
        icon=":material/error:",
    )

active_execution: dict[str, Any] | None = st.session_state.get("active_execution")

# KPI Telemetry Strip
avg_ms = (
    sum(float(r.get("total_duration_ms", 0.0)) for r in exec_list) / len(exec_list)
    if exec_list
    else 0.0
)
recent_latencies = [
    round(float(r.get("total_duration_ms", 0.0)), 1) for r in reversed(exec_list[:8])
]
completed_count = sum(1 for r in exec_list if r.get("status") == "completed")
pass_rate = (completed_count / len(exec_list) * 100.0) if exec_list else 100.0

with st.grid(4, gap="small"):
    if active_execution:
        wf_status = str(active_execution.get("status", "unknown"))
        tokens = active_execution.get("total_tokens") or {}
        eval_data = active_execution.get("evaluation") or {}
        score = eval_data.get("overall_score")

        st.metric(
            "Workflow status",
            wf_status.replace("_", " ").title(),
            delta=(
                f"{active_execution.get('provider', '').upper()} · {active_execution.get('model')}"
            ),
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Cycle time",
            f"{float(active_execution.get('total_duration_ms', 0.0)):.1f} ms",
            delta=f"{len(active_execution.get('timeline') or [])} stage transitions",
            delta_arrow="off",
            chart_data=recent_latencies or None,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total tokens",
            f"{int(tokens.get('total_tokens', 0)):,}",
            delta=(
                f"{int(tokens.get('prompt_tokens', 0)):,} in / "
                f"{int(tokens.get('completion_tokens', 0)):,} out"
            ),
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Evaluation score",
            f"{float(score) * 100:.0f}%" if score is not None else "Pending",
            delta="Policy compliant"
            if eval_data.get("policy_compliance", 1.0) == 1.0
            else "Flagged",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
    else:
        st.metric(
            "Orchestrator state",
            "Standby",
            delta=f"{str(selected_provider).upper()} ready",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Avg cycle time",
            f"{avg_ms:.1f} ms" if exec_list else "0.0 ms",
            delta=f"{len(exec_list)} tracked run(s)",
            delta_arrow="off",
            chart_data=recent_latencies or None,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Workflow health",
            f"{pass_rate:.0f}%",
            delta=f"{completed_count} completed",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Indexed assets",
            f"{len(tool_list)} tools",
            delta=f"{len(kb_docs)} knowledge docs",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

# Bento Hero: Topology Graph + Live Telemetry Stream
topo_slot, logs_slot, badge_slot = _render_topology_and_logs(active_execution, exec_list)
activity_slot = st.empty()

if active_execution and active_execution.get("status") == "awaiting_approval":
    _render_approval_gate(
        active_execution,
        topo_slot=topo_slot,
        logs_slot=logs_slot,
        badge_slot=badge_slot,
        activity_slot=activity_slot,
        exec_list=exec_list,
    )

# Bottom Command Input
chat_submission = st.chat_input(
    "Submit enterprise prompt (attach PDF, Word, MD, TXT, CSV, JSON optional)...",
    accept_file="multiple",
    file_type=UPLOAD_FILE_TYPES,
    submit_mode="disable",
    key="eaap_chat_input",
)

# Compact Benchmark Prompt Chips (only when idle on current thread)
chosen_chip_prompt: str | None = None
if active_execution is None and not chat_submission:
    picked = st.pills(
        "Benchmark queries",
        options=list(BENCHMARK_PROMPTS.keys()),
        label_visibility="collapsed",
        key=f"bench_pills_{st.session_state['conversation_id']}",
    )
    if picked:
        chosen_chip_prompt = BENCHMARK_PROMPTS[str(picked)]

if chat_submission or chosen_chip_prompt:
    if chat_submission is not None and not isinstance(chat_submission, str):
        raw_text = str(chat_submission.text or "").strip()
        attached_files = list(chat_submission.files or [])
        if not raw_text and attached_files:
            names = ", ".join(f"`{f.name}`" for f in attached_files)
            raw_text = f"Analyze {names} and summarize key architecture, skills, and risks."
    else:
        raw_text = str(chat_submission or chosen_chip_prompt or "").strip()
        attached_files = []

    if len(raw_text) < 3:
        st.warning("Enter at least 3 characters.", title="Prompt too short", icon=":material/info:")
    elif _submit_prompt(
        raw_text,
        uploaded_files=attached_files,
        provider=str(selected_provider or default_provider),
        model_override=model_override,
        require_approval=require_approval,
        topo_slot=topo_slot,
        logs_slot=logs_slot,
        badge_slot=badge_slot,
        activity_slot=activity_slot,
        exec_list=exec_list,
    ):
        st.rerun()

# Analytical Tabs
tab_brief, tab_perf, tab_plan, tab_audit = st.tabs(
    [
        ":material/chat: Executive brief & thread",
        ":material/monitoring: Performance & ledger",
        ":material/account_tree: Plan & tool evidence",
        ":material/security: Governance & audit",
    ]
)

with tab_brief:
    if active_execution:
        ok_conv, conv_data = api_request(
            "GET", f"/api/v1/conversations/{st.session_state['conversation_id']}"
        )
        messages = conv_data.get("messages", []) if ok_conv else []
        cur_exec_id = active_execution.get("execution_id")
        for msg in [m for m in messages if m.get("execution_id") != cur_exec_id]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        with st.chat_message("user"):
            st.markdown(active_execution.get("user_query", ""))

        with st.chat_message("assistant"):
            timeline = active_execution.get("timeline") or []
            wf_status = str(active_execution.get("status", "completed"))
            if timeline:
                step_lbl = (
                    f"Executed {len(timeline)} orchestration stages "
                    f"({float(active_execution.get('total_duration_ms', 0.0)):.1f} ms)"
                )
                with st.status(
                    step_lbl,
                    type="compact",
                    state="error" if wf_status == "failed" else "complete",
                ):
                    for step in timeline:
                        with st.status(
                            f"{step['agent'].replace('_', ' ').title()} · {step['duration_ms']} ms",
                            type="step",
                            state="error" if step["status"] == "failed" else "complete",
                        ):
                            st.write(step["summary"])

            if active_execution.get("final_response"):
                st.markdown(active_execution["final_response"])
            elif active_execution.get("analysis"):
                st.markdown(active_execution["analysis"])

            prop_args = (active_execution.get("proposed_action") or {}).get("arguments") or {}
            exec_id = str(active_execution.get("execution_id") or "")
            if prop_args.get("content") or active_execution.get("final_response"):
                raw_name = str(prop_args.get("filename") or "eaap-report.md")
                file_stem = Path(raw_name).stem or "eaap-report"
                pdf_bytes = _fetch_exported_report(exec_id, "pdf", wf_status)
                docx_bytes = _fetch_exported_report(exec_id, "docx", wf_status)
                with st.container(horizontal=True):
                    if pdf_bytes:
                        st.download_button(
                            "Download PDF (.pdf)",
                            data=pdf_bytes,
                            file_name=f"{file_stem}.pdf",
                            mime="application/pdf",
                            type="primary",
                            icon=":material/picture_as_pdf:",
                            key=f"dl_pdf_{exec_id}",
                        )
                    if docx_bytes:
                        st.download_button(
                            "Download Word (.docx)",
                            data=docx_bytes,
                            file_name=f"{file_stem}.docx",
                            mime=(
                                "application/vnd.openxmlformats-officedocument."
                                "wordprocessingml.document"
                            ),
                            icon=":material/description:",
                            key=f"dl_docx_{exec_id}",
                        )
    else:
        st.caption(
            "Select a benchmark pill above, submit a query below, or pick a run in the sidebar."
        )

with tab_perf:
    _render_analytics_tab(active_execution, exec_list)

with tab_plan:
    if active_execution:
        col_plan, col_ev = st.columns(2, gap="medium")
        with col_plan, st.container(border=True):
            st.markdown("**Planner task plan**")
            for step in active_execution.get("plan") or []:
                tools = ", ".join(step.get("tools") or []) or "none"
                st.markdown(
                    f"- **{step.get('step_id', '')} · {step.get('agent', '').title()}**: "
                    f"{step.get('objective', '')} _(tools: {tools})_"
                )
        with col_ev, st.container(border=True):
            st.markdown("**Researcher tool & KB evidence**")
            for item in active_execution.get("research_results") or []:
                with st.expander(f"{item.get('tool', 'source')} — {item.get('title', 'Evidence')}"):
                    st.json(item.get("data"))
    else:
        st.caption("Task plan and tool citations appear here once an execution runs.")

with tab_audit:
    if active_execution:
        col_eval, col_exec_res = st.columns(2, gap="medium")
        with col_eval, st.container(border=True, height="stretch"):
            st.markdown("**Evaluation metrics**")
            st.json(active_execution.get("evaluation") or {})
        with col_exec_res, st.container(border=True, height="stretch"):
            st.markdown("**Executor result**")
            st.json(active_execution.get("execution_result") or {})

        with st.container(border=True):
            st.markdown("**SQLite audit events**")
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
                    alt="Chronological security and lifecycle audit log",
                )
            else:
                st.caption("No audit events recorded.")
    else:
        st.caption("Evaluation scores and audit trail populate during execution.")
