# Enterprise Agentic AI Platform (EAAP) — System Design

## 1. Architectural Overview
EAAP is organized into **eight decoupled layers** so that the UI, API gateway, agent graph, LLM providers, tools, persistence, security policies, and observability evolve independently.

```mermaid
flowchart TD
    UI["Layer 1: Streamlit Dashboard (HTTP Client)"] --> API["Layer 2: FastAPI Gateway (/api/v1/*)"]
    API --> ORCH["Layer 3: LangGraph Orchestrator"]
    ORCH --> LLM["Layer 4: LLM Provider Factory (Mock / Ollama / OpenAI)"]
    ORCH --> TOOLS["Layer 5: Allowlisted Tool Registry & MCP Interface"]
    ORCH --> MEM["Layer 6: SQLite Memory & Checkpoint Store"]
    TOOLS --> SEC["Layer 7: Security Policy & Path Confinement"]
    API --> SEC
    ORCH --> OBS["Layer 8: Structured JSON Logs, Audit Trail & Evaluation"]
```

## 2. Eight-Layer Breakdown

| Layer | Technology (Phase 1 · v0.1) | Responsibilities | Phase 2+ Evolution |
|---|---|---|---|
| **1. User Interface** | Streamlit | Chat console, provider selector, live pipeline status, execution timeline, HITL approve/reject controls, conversation history | SSE/WebSocket live streaming & advanced analytics |
| **2. API Gateway** | FastAPI + Uvicorn | Request validation, correlation IDs, workflow invocation, HITL endpoints, conversation history, `/health` | Auth/JWT, rate limiting, API gateway |
| **3. Agent Orchestration** | LangGraph `StateGraph` | Shared typed `AgentState`, 5 specialist agents, conditional routing, HITL interrupt/resume, retry & error recovery | Parallel subgraphs, dynamic multi-supervisor routing |
| **4. LLM Abstraction** | `BaseLLMProvider` | Uniform async contract across `MockLLMProvider`, `OllamaLLMProvider`, and `OpenAILLMProvider` | Token budgeting, fallback chains, evaluation harness |
| **5. Tool Execution** | `ToolRegistry` + Pydantic | Typed I/O schemas, allowlisting, timeouts, safe AST calculator, KB/doc search, data analysis, sandboxed report writer, MCP descriptors | Full MCP server/client transport |
| **6. Memory & Persistence** | `sqlite3` (`data/eaap.db`) | Short-term conversation history, execution snapshots, distilled long-term memory, durable LangGraph checkpoints | PostgreSQL + pgvector + Redis cache |
| **7. Security** | Policy & Sanitization | Query bounds, no arbitrary shell/`eval`, output path confinement, API key `SecretStr` redaction, HITL write gates, immutable audit events | RBAC, KMS secrets, OAuth2 scopes |
| **8. Observability & Eval** | JSON Logging + `evaluate_workflow_state` | Request/execution IDs, per-agent latency, token counts, completeness/groundedness/policy scoring | OpenTelemetry, Prometheus, Grafana, Langfuse |

## 3. Initial API Contract
- `GET /health` — Subsystem readiness (database ping, registered tools, available LLM providers).
- `POST /api/v1/agent/run` — Validate input and run the LangGraph multi-agent workflow (pausing at `approval_gate` if required).
- `GET /api/v1/agent/{id}` — Fetch full execution status, shared state, timeline, evaluation, and audit events.
- `POST /api/v1/agent/{id}/approve` — Approve pending sensitive action and resume checkpointed graph execution.
- `POST /api/v1/agent/{id}/reject` — Reject pending sensitive action and resume safely without running write tools.
- `GET /api/v1/conversations/{id}` — Retrieve conversation messages and linked workflow runs.
- `GET /api/v1/executions` — List recent workflow executions for analytics and history panels.
- `GET /api/v1/tools` — Inspect allowlisted tools and MCP-compatible tool descriptors.
