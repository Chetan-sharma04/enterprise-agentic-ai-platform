# Agent Workflow & LangGraph State Machine

## 1. Specialist Agents & Control Nodes

### Specialist Agents
1. **Planner (`planner.py`)**: Interprets `user_query` and recent conversation context, discovers allowlisted tools, produces a structured multi-step plan, and determines whether sensitive execution (`save_report`) requires human approval.
2. **Researcher (`researcher.py`)**: Runs read-only and compute tools (`knowledge_lookup`, `document_search`, `datetime_utility`, `calculator`, `task_status`) via `ToolRegistry` and synthesizes cited evidence into `research_results`.
3. **Analyst (`analyst.py`)**: Runs `data_analysis` on quantitative benchmarks, generates a structured Markdown evaluation (`Executive Summary`, `Advantages`, `Disadvantages & Risks`, `Recommendations`), and prepares `proposed_action`.
4. **Executor (`executor.py`)**: Performs authorized actions strictly through `ToolRegistry` after verifying `approval_status`. Refuses write execution if human approval was required and not granted.
5. **Reviewer (`reviewer.py`)**: Combines deterministic evaluation (`evaluate_workflow_state`) and LLM review to verify completeness, evidence grounding, and policy compliance.

### Control Nodes
- **Router (`edges.py`)**: Conditional transitions after error checks, `approval_gate`, and `reviewer`.
- **Approval Gate (`approval_gate`)**: Uses LangGraph `interrupt(...)` backed by `SQLiteCheckpointSaver` to persist state and pause execution until a human calls `/approve` or `/reject`.
- **Error Handler (`error_handler`)**: Captures unexpected agent/LLM failures, sanitizes error text, logs structured audit events, and safely routes to `finalizer`.
- **Finalizer (`finalizer`)**: Assembles `final_response`, persists assistant conversation turn and distilled long-term memory in SQLite, and marks completion status.

## 2. State Machine Flow

```mermaid
flowchart LR
    START((Start)) --> P["Planner"]
    P --> R["Researcher"]
    R --> A["Analyst"]
    A --> G{"Approval Gate (HITL)"}
    G -- "approved / not_required" --> E["Executor"]
    G -- "rejected" --> V["Reviewer"]
    E --> V["Reviewer"]
    V -- "retry (retry_count < max_retries)" --> P
    V -- "passed or max retries reached" --> F["Finalizer"]
    P -. "error" .-> ERR["Error Handler"]
    R -. "error" .-> ERR
    A -. "error" .-> ERR
    E -. "error" .-> ERR
    ERR --> F
    F --> END((End))
```

## 3. Human-in-the-Loop Pause & Resume
1. When `require_approval=True` and a write-restricted tool (`save_report`) is proposed, `approval_gate` invokes `langgraph.types.interrupt(...)`.
2. LangGraph persists the exact node state and pending writes into SQLite (`graph_checkpoints` and `graph_writes`).
3. FastAPI returns HTTP `200` with `status="awaiting_approval"` and `proposed_action` details.
4. Calling `POST /api/v1/agent/{id}/approve` (or `/reject`) resumes the exact graph thread via `Command(resume=...)` from the SQLite checkpoint — surviving even full API server restarts.
