# Enterprise Agentic AI Platform (EAAP)

A modular, **local-first**, provider-independent multi-agent orchestration platform built with **LangGraph**, **FastAPI**, **Streamlit**, **SQLite**, and pluggable LLM providers (`Mock`, `Ollama`, `OpenAI`) — designed for ₹0 infrastructure cost on Apple Silicon (16 GB RAM).

---

## 1. Product Vision & First Working Use Case

**Enterprise Agentic AI Platform (EAAP)** coordinates specialist AI agents over a typed shared state graph with explicit routing, allowlisted tool execution, SQLite persistence, security guardrails, and human-in-the-loop (HITL) approval gates.

**Reference Use Case:**
> *"Analyze the advantages and disadvantages of implementing an enterprise RAG system for a manufacturing company."*

1. **Planner Agent** interprets intent, checks conversation history, and creates a structured task plan.
2. **Researcher Agent** gathers evidence from allowlisted read/compute tools (`knowledge_lookup`, `document_search`, `calculator`, `datetime_utility`).
3. **Analyst Agent** evaluates quantitative metrics (`data_analysis`), synthesizes advantages, disadvantages, risks, and recommendations, and drafts an executive report.
4. **Approval Gate (HITL)** pauses execution via a persistent LangGraph checkpoint before sensitive write operations (`save_report`).
5. **Executor Agent** executes authorized allowlisted actions only after human approval (or skips safely when rejected).
6. **Reviewer Agent** validates completeness, evidence grounding, and policy compliance (with conditional retry routing if checks fail).
7. **Finalizer** produces the final response, persists conversation & long-term memory in SQLite, and records quality evaluation metrics.

---

## 2. Eight-Layer Architecture

```mermaid
flowchart TD
    UI["Layer 1: Streamlit UI (HTTP Client)"] --> API["Layer 2: FastAPI Gateway"]
    API --> GRAPH["Layer 3: LangGraph StateGraph Orchestration"]
    GRAPH --> LLM["Layer 4: LLM Provider Factory (Mock / Ollama / OpenAI)"]
    GRAPH --> TOOLS["Layer 5: Allowlisted Tool Registry & MCP Descriptors"]
    GRAPH --> MEM["Layer 6: SQLite Persistence & Checkpointer"]
    API --> SEC["Layer 7: Security Guardrails & Audit Log"]
    TOOLS --> SEC
    GRAPH --> OBS["Layer 8: JSON Logs, Metrics & Evaluation"]
```

| Layer | Technology | Implemented in Week 1 | Planned Phase 2+ Roadmap |
|---|---|---|---|
| **1. User Interface** | Streamlit | Chat prompt, provider selector, live pipeline cards, timeline, HITL approve/reject controls, conversation history | Streaming token UI & multi-tenant analytics |
| **2. API Gateway** | FastAPI + Uvicorn | `/health`, `/api/v1/agent/run`, `/api/v1/agent/{id}`, `/approve`, `/reject`, `/conversations/{id}`, `/executions`, `/tools` | Auth/JWT, rate limiting |
| **3. Agent Orchestration** | LangGraph `StateGraph` | Shared `AgentState`, 5 specialist agents, `approval_gate` HITL interrupt/resume, retry loop, `error_handler`, `finalizer` | Dynamic supervisor & parallel subgraphs |
| **4. LLM Abstraction** | `BaseLLMProvider` | Deterministic `MockLLMProvider`, `OllamaLLMProvider` (`qwen2.5:3b` default), `OpenAILLMProvider` | Model routing, token budgets, fallback chains |
| **5. Tool Execution** | `ToolRegistry` + Pydantic | AST-safe `calculator`, `datetime_utility`, `document_search`, `knowledge_lookup`, `data_analysis`, `task_status`, `save_report`, plus MCP schema export | Live MCP server/client transport |
| **6. Memory & Persistence** | SQLite (`sqlite3`) | Conversations, messages, execution state snapshots, distilled long-term memory, audit events, LangGraph checkpoints | PostgreSQL + `pgvector` + Redis |
| **7. Security** | Policy & Sanitization | Query bounds, tool allowlisting, no arbitrary shell/`eval`, path confinement (`data/outputs/`), `SecretStr` redaction, HITL gates | RBAC, OAuth2 scopes, external secret manager |
| **8. Observability & Eval** | JSON Logging + Evaluator | Correlation IDs (`request_id`, `execution_id`), per-step latency, token aggregation, deterministic quality/policy evaluation | OpenTelemetry, Prometheus, Grafana, Langfuse |

---

## 3. Repository Structure

```text
enterprise-agentic-ai-platform/
├── src/
│   └── eaap/
│       ├── __init__.py
│       ├── main.py                      # FastAPI entrypoint & lifespan setup
│       ├── api/
│       │   ├── dependencies.py          # App state & DI wiring
│       │   └── routes/
│       │       ├── health.py            # GET /health
│       │       └── agents.py            # Workflow, HITL, conversation & tool endpoints
│       ├── agents/
│       │   ├── base.py                  # Timeline & token aggregation helpers
│       │   ├── planner.py               # Intent decomposition & tool planning
│       │   ├── researcher.py            # Read/compute tool execution & evidence synthesis
│       │   ├── analyst.py               # Structured decision analysis & action drafting
│       │   ├── executor.py              # Policy-checked authorized action execution
│       │   └── reviewer.py              # Groundedness, completeness & policy validation
│       ├── graph/
│       │   ├── state.py                 # Typed AgentState definition
│       │   ├── nodes.py                 # Graph node wrappers, HITL gate, error & finalizer nodes
│       │   ├── edges.py                 # Conditional routing functions
│       │   └── workflow.py              # Compiled LangGraph workflow & orchestrator service
│       ├── llm/
│       │   ├── base.py                  # BaseLLMProvider contract & JSON parser
│       │   ├── factory.py               # Provider resolver (mock | ollama | openai)
│       │   ├── mock_provider.py         # Deterministic zero-cost test/dev provider
│       │   ├── ollama_provider.py       # Local Ollama REST adapter
│       │   └── openai_provider.py       # Official AsyncOpenAI adapter
│       ├── tools/
│       │   ├── interfaces.py            # BaseDocumentRetriever (RAG) & MCPToolProviderProtocol
│       │   ├── registry.py              # Allowlisted registry, timeouts & MCP descriptor export
│       │   ├── calculator.py            # Safe AST arithmetic evaluator
│       │   └── enterprise.py            # Built-in enterprise tools & default registry
│       ├── core/
│       │   ├── config.py                # Pydantic Settings loaded from .env
│       │   ├── logging.py               # Structured JSON logs with secret redaction
│       │   ├── security.py              # Validation, sanitization & path confinement
│       │   └── evaluation.py            # Deterministic workflow quality evaluator
│       ├── models/
│       │   └── requests.py              # API request, response, timeline & tool schemas
│       └── memory/
│           ├── conversation.py          # SQLite persistence (conversations, audit, memory)
│           └── checkpointer.py          # Durable SQLite LangGraph BaseCheckpointSaver
├── frontend/
│   └── app.py                           # Streamlit control plane & workflow dashboard
├── data/
│   └── knowledge_base/                  # Curated local enterprise docs & structured KB records
├── tests/
│   ├── unit/                            # Config, LLM, tools, security, memory & agent tests
│   └── integration/                     # LangGraph HITL/retry & FastAPI endpoint tests
├── docs/
│   ├── architecture/
│   │   ├── system-design.md
│   │   └── agent-workflow.md
│   └── adr/
│       └── 001-local-first-architecture.md
├── scripts/
│   ├── run_demo.py                      # End-to-end CLI demo of Week 1 acceptance query
│   └── dev.sh                           # Helper script for backend, frontend, demo & checks
├── .github/workflows/
│   └── ci.yml                           # Ruff, MyPy, and Pytest CI workflow
├── .env.example
├── .gitignore
└── pyproject.toml
```

---

## 4. Quickstart (Local Mac / Python 3.12 + `uv`)

### Prerequisites
- Python `3.12` (managed automatically by `uv`)
- [`uv`](https://docs.astral.sh/uv/) package manager
- Git

### 1. Setup Environment & Dependencies
```bash
cd enterprise-agentic-ai-platform
uv python install 3.12
uv sync
cp .env.example .env
```

The default `.env` uses `LLM_PROVIDER=mock`, requiring **zero API keys**, **zero Docker**, and **zero cloud cost**.

### 2. Run Terminal 1 — FastAPI Backend
```bash
uv run uvicorn eaap.main:app --reload --app-dir src
```
- Backend API: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 3. Run Terminal 2 — Streamlit UI
```bash
uv run streamlit run frontend/app.py
```
- Frontend Dashboard: `http://localhost:8501`

### 4. Optional: Run the CLI Acceptance Demo
```bash
uv run python scripts/run_demo.py
```

---

## 5. Switching LLM Providers (No Orchestration Code Changes)

Update `LLM_PROVIDER` in `.env` or pick a provider directly in the Streamlit sidebar / API request payload:

- **Mock (`mock`)** — Default deterministic offline mode for tests and UI verification.
- **Ollama (`ollama`)** — Local Apple Silicon inference. Start Ollama and pull a 3B quantized model suited for 16 GB unified memory:
  ```bash
  ollama pull qwen2.5:3b
  ```
- **OpenAI (`openai`)** — Set `OPENAI_API_KEY` and `OPENAI_MODEL=gpt-4o-mini` in `.env`.

---

## 6. Initial API Contract

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service readiness, SQLite health, available providers, registered tools |
| `POST` | `/api/v1/agent/run` | Start a new multi-agent workflow run |
| `GET` | `/api/v1/agent/{id}` | Retrieve execution state, timeline, evaluation, and audit trail |
| `POST` | `/api/v1/agent/{id}/approve` | Approve paused action and resume checkpointed workflow |
| `POST` | `/api/v1/agent/{id}/reject` | Reject paused action and complete workflow without sensitive writes |
| `GET` | `/api/v1/conversations/{id}` | Retrieve persisted conversation messages and execution summaries |
| `GET` | `/api/v1/executions` | List recent workflow runs |
| `GET` | `/api/v1/tools` | List allowlisted tools and MCP-compatible schemas |

---

## 7. Quality Checks & Tests

```bash
uv run ruff check src tests frontend scripts
uv run mypy src
uv run pytest --cov=eaap --cov-report=term-missing
```

Or run all checks together via:
```bash
./scripts/dev.sh check
```

---

## 8. Architecture Documentation
- [System Design (8 Layers)](docs/architecture/system-design.md)
- [Agent Workflow & State Machine](docs/architecture/agent-workflow.md)
- [ADR 001: Local-First Architecture](docs/adr/001-local-first-architecture.md)
