# Enterprise Agentic AI Platform (EAAP)

A modular, **local-first**, provider-independent multi-agent orchestration platform built with **LangGraph**, **FastAPI**, **Streamlit**, **SQLite**, and pluggable LLM providers (`Mock`, `Ollama`, `OpenAI`) — engineered for **₹0 infrastructure cost** on Apple Silicon (16 GB RAM).

---

## 1. Platform Overview & Key Capabilities

**EAAP** orchestrates five specialist AI agents over a typed LangGraph state machine with real-time Server-Sent Events (SSE) streaming, allowlisted tool execution, durable SQLite checkpointing, multi-format document ingestion, Human-in-the-Loop (HITL) approval gates, and downloadable PDF / Word (`.docx`) executive reports.

- **Provider-Independent Orchestration:** Switch seamlessly between deterministic `mock` (offline CI/dev), `ollama` (local Apple Silicon models like `qwen2.5:3b`), and `openai` (`gpt-4o-mini` / `gpt-4o`) without altering agent or graph logic.
- **Real-Time Per-Agent Streaming:** Streams live `stage_started` and `stage_completed` events over SSE so the UI highlights the exact agent thinking (`Planner` → `Researcher` → `Analyst` → `Approval Gate` → `Executor` → `Reviewer` → `Finalizer`).
- **Human-in-the-Loop Governance:** Sensitive write actions (`save_report`) pause via LangGraph `interrupt()` backed by a custom `SQLiteCheckpointSaver` and resume safely across restarts via `/approve` or `/reject`.
- **Multi-Format Local Knowledge Upload (Git-Safe):** Upload `.pdf`, `.docx`, `.doc`, `.md`, `.txt`, `.csv`, `.json`, `.yaml`, `.rst`, or `.log` files into `data/uploads/` (gitignored so user documents stay strictly on your machine).
- **Executive Exports & Evaluation:** Export any run's report as **PDF (`.pdf`)** or **Word (`.docx`)** and inspect completeness, groundedness, and policy-compliance scores alongside an immutable SQLite audit trail.

---

## 2. System Architecture (8 Layers)

```mermaid
flowchart TB
    subgraph L1["Layer 1 — User Interface (Streamlit Command Center)"]
        UI["Chat Console · Live ECharts Topology · HITL Controls · PDF/DOCX Download"]
    end

    subgraph L2["Layer 2 — API Gateway (FastAPI + Uvicorn)"]
        API["REST Endpoints (/health, /agent/run, /approve, /reject, /export, /knowledge)"]
        SSE["SSE Streamer (/agent/run/stream, /approve/stream, /reject/stream)"]
    end

    subgraph L3["Layer 3 — Agent Orchestration (LangGraph StateGraph)"]
        P["Planner"] --> R["Researcher"] --> A["Analyst"] --> G{"Approval Gate (HITL)"}
        G -- "approved / not required" --> E["Executor"]
        G -- "rejected" --> V["Reviewer"]
        E --> V
        V -- "retry within budget" --> P
        V -- "passed" --> F["Finalizer"]
        P -. "error" .-> ERR["Error Handler"]
        R -. "error" .-> ERR
        A -. "error" .-> ERR
        E -. "error" .-> ERR
        ERR --> F
    end

    subgraph L4["Layer 4 — LLM Abstraction"]
        LLM["LLMProviderFactory -> MockLLMProvider | OllamaLLMProvider | OpenAILLMProvider"]
    end

    subgraph L5["Layer 5 — Tool Execution & Retrieval"]
        TOOLS["Allowlisted ToolRegistry (calculator, document_search, knowledge_lookup, data_analysis, datetime_utility, task_status, save_report)"]
        INGEST["Multi-Format Ingestion (pypdf, python-docx, text/CSV/JSON)"]
    end

    subgraph L6["Layer 6 — Memory & Persistence (SQLite WAL)"]
        DB[("data/eaap.db: conversations, messages, executions, audit_events, long_term_memory, graph_checkpoints")]
        LOCAL["data/knowledge_base/ (sample) + data/uploads/ (gitignored) + data/outputs/ (gitignored)"]
    end

    subgraph L7L8["Layers 7 & 8 — Security, Observability & Evaluation"]
        SEC["Query Validation · Path Confinement · SecretStr Redaction · No Shell/Eval"]
        OBS["JSON Correlation Logs · Latency & Token Metrics · evaluate_workflow_state()"]
    end

    UI <-->|"HTTP / SSE"| API
    UI <-->|"SSE"| SSE
    API --> L3
    SSE --> L3
    L3 <--> LLM
    L3 <--> TOOLS
    TOOLS <--> INGEST
    INGEST <--> LOCAL
    L3 <--> DB
    API --> SEC
    TOOLS --> SEC
    L3 --> OBS
```

---

## 3. End-to-End Request & HITL Execution Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI Gateway
    participant LG as LangGraph StateGraph
    participant Tools as ToolRegistry & Retriever
    participant DB as SQLite Store & Checkpointer

    User->>UI: Upload docs (optional) + submit prompt
    opt Files attached
        UI->>API: POST /api/v1/knowledge/upload
        API->>API: Validate & extract text (pypdf / python-docx)
        API-->>UI: Saved locally to data/uploads/ (gitignored)
    end

    UI->>API: POST /api/v1/agent/run/stream (SSE)
    API->>DB: Save user turn & audit event (workflow_started)
    API->>LG: compiled.astream(initial_state, stream_mode="updates")

    LG-->>UI: stage_started (planner)
    Note over LG: Planner creates 4-step plan & sets approval_required
    LG-->>UI: stage_completed (planner -> researcher)

    LG->>Tools: document_search + knowledge_lookup + calculator + datetime
    Tools-->>LG: Ranked DocumentChunks & verified metrics
    LG-->>UI: stage_completed (researcher -> analyst)

    Note over LG: Analyst runs data_analysis & drafts Markdown report
    LG-->>UI: stage_completed (analyst -> approval_gate)

    LG->>DB: Persist checkpoint & pause via interrupt()
    API-->>UI: complete (status="awaiting_approval")

    User->>UI: Inspect artifact & click "Approve & execute"
    UI->>API: POST /api/v1/agent/{id}/approve/stream
    API->>LG: compiled.astream(Command(resume={approved: True}))
    LG->>Tools: Executor invokes save_report -> data/outputs/*.md
    LG->>LG: Reviewer runs evaluate_workflow_state()
    LG->>DB: Save assistant turn, long_term_memory, audit log
    API-->>UI: complete (status="completed", score, timeline)

    User->>UI: Click Download PDF or Word (.docx)
    UI->>API: GET /api/v1/agent/{id}/export?format=pdf|docx
    API-->>UI: Formatted binary report stream
```

---

## 4. Document Ingestion, Indexing, Retrieval, Vector Store & Embeddings

A core design goal of EAAP is keeping **Phase 1 (v0.1) zero-dependency and ₹0** while structuring retrieval behind a clean interface so **embeddings and a vector store drop in cleanly in Phase 2**.

```mermaid
flowchart LR
    subgraph Current["Phase 1 (v0.1) Implemented (Local-First, ₹0)"]
        UP["Uploaded Files<br/>data/uploads/ (gitignored)<br/>+ data/knowledge_base/"] --> EXT["Multi-Format Extractor<br/>src/eaap/core/ingestion.py<br/>(pypdf, python-docx, text/CSV/JSON)"]
        EXT --> CHUNK["Section Chunker<br/>Splits on '## ' headers<br/>or 1,200-char windows"]
        CHUNK --> LEX["Lexical + Filename Scorer<br/>LocalDocumentRetriever<br/>(token freq + filename boost + recency fallback)"]
        LEX --> TOPK["Top-K DocumentChunks<br/>(BaseDocumentRetriever Protocol)"]
    end

    subgraph Phase2["Phase 2 Target Upgrade (Same Protocol)"]
        EXT2["Extracted Text"] --> SEM["Semantic / Recursive Chunker<br/>(with overlap & metadata tags)"]
        SEM --> EMB["Embedding Model<br/>(OpenAI text-embedding-3-small<br/>or Ollama nomic-embed-text)"]
        EMB --> VDB[("Vector Store<br/>PostgreSQL + pgvector / Qdrant / FAISS")]
        VDB --> HYB["Hybrid Retrieval<br/>(Dense Cosine + Sparse BM25 + Reranker)"]
        HYB --> TOPK
    end

    TOPK --> RES["ResearcherAgent (document_search tool)"]
```

### How It Works Today (Phase 1 / v0.1 Implementation)
1. **Git-Safe Local Storage (`data/uploads/` vs. `data/knowledge_base/`):**
   - Sample enterprise documents live in `data/knowledge_base/` (`manufacturing_rag_guide.md`, `enterprise_ai_governance.md`, `kb_records.json`) and are tracked in git so the platform works immediately on clone.
   - Any document you upload through the UI or `POST /api/v1/knowledge/upload` is validated by `resolve_safe_output_path()` and saved strictly inside **`data/uploads/`**, which is listed in `.gitignore` — **your personal resumes, portfolios, and company docs never leave your machine or get pushed to GitHub**.
2. **Multi-Format Extraction ([ingestion.py](src/eaap/core/ingestion.py)):**
   - **PDF (`.pdf`):** Parsed page-by-page with `pypdf`, formatting each page under a `## Page N` heading for clean section attribution.
   - **Word (`.docx` / `.doc`):** `.docx` headings, paragraphs, and table rows are extracted via `python-docx` into Markdown; `.doc` supports ZIP-wrapped, HTML/text, and legacy UTF-16LE/ASCII text runs.
   - **Structured & Plain Text:** `.md`, `.txt`, `.csv`, `.tsv`, `.json`, `.yaml`, `.yml`, `.rst`, `.log`.
3. **Chunking & Indexing (`LocalDocumentRetriever` in [enterprise.py](src/eaap/tools/enterprise.py)):**
   - **Why no vector DB in Phase 1 (v0.1)?** Installing a standalone vector server or paying for embedding API calls on every upload violates the ₹0 local-first Phase 1 constraint.
   - Instead, `LocalDocumentRetriever` performs **on-the-fly section chunking** (splitting on `\n## ` headings or 1,200-char slices) and **lexical + filename-weighted scoring** (`token frequency + 3× filename token match`), plus a **recency fallback** so newly uploaded files still surface on broad prompts like *"Summarize my uploaded resume"*.
   - **Structured KB & Long-Term Memory:** `knowledge_lookup` separately queries `kb_records.json` and distilled insights saved in SQLite's `long_term_memory` table after completed runs.

### How Vector Store & Embeddings Integrate in Phase 2
- `ResearcherAgent` interacts strictly through the **`BaseDocumentRetriever`** protocol (`search(query: str, top_k: int) -> list[DocumentChunk]` in [interfaces.py](src/eaap/tools/interfaces.py)).
- To enable semantic vector search later:
  1. Generate embeddings for each chunk using `OpenAI` (`text-embedding-3-small`) or local `Ollama` (`nomic-embed-text`).
  2. Persist chunk text, metadata (`source`, `page`, `eco_revision`), and embedding vectors into **PostgreSQL + `pgvector`** (or FAISS/Qdrant).
  3. Register a `PgVectorRetriever` implementing `BaseDocumentRetriever` in `build_default_tool_registry()` — **zero changes required** in `ResearcherAgent`, `AnalystAgent`, LangGraph, or FastAPI routes.

---

## 5. Implemented vs. Roadmap Matrix

| Capability | Phase 1 (v0.1) Implemented | Phase 2+ Roadmap |
|---|---|---|
| **Orchestration** | LangGraph `StateGraph`, 5 agents, retry edge, `error_handler`, HITL `interrupt()` / `Command(resume=...)` | Multi-supervisor subgraphs |
| **API Gateway** | FastAPI REST + SSE `/stream` endpoints, `/health`, `/export` (PDF/DOCX/MD), `/knowledge/upload` | JWT auth, rate limiting |
| **Frontend UI** | Dark Architect Command Center (Streamlit 1.68), live ECharts topology & charts, multi-file upload, PDF/DOCX downloads | Streaming token output |
| **LLM Providers** | `MockLLMProvider`, `OllamaLLMProvider` (`qwen2.5:3b`), `OpenAILLMProvider` | Model routing & fallback policies |
| **Tools & MCP** | 7 allowlisted Pydantic tools + `export_mcp_tools()` MCP JSON Schema descriptors | Live MCP server/client transport |
| **Ingestion & RAG** | Multi-format extraction + `LocalDocumentRetriever` behind `BaseDocumentRetriever` | Dense embeddings + `pgvector` hybrid search |
| **Persistence** | SQLite WAL (`conversations`, `messages`, `executions`, `audit_events`, `long_term_memory`, `graph_checkpoints`) | PostgreSQL + Redis |
| **Security & Eval** | Input bounds, path confinement, AST calculator (no `eval`/shell), `SecretStr` redaction, deterministic quality evaluator | RBAC, KMS, OpenTelemetry, Langfuse |

---

## 6. Repository Structure

```text
enterprise-agentic-ai-platform/
├── .streamlit/config.toml               # Dark Architect theme (Inter + JetBrains Mono)
├── src/eaap/
│   ├── main.py                          # FastAPI entrypoint & lifespan initialization
│   ├── api/
│   │   ├── dependencies.py              # Request-scoped DI accessors
│   │   └── routes/
│   │       ├── health.py                # GET /health
│   │       └── agents.py                # Workflows, SSE streams, HITL, KB upload, PDF/DOCX export
│   ├── agents/                          # planner, researcher, analyst, executor, reviewer, base
│   ├── graph/                           # state.py, nodes.py, edges.py, workflow.py
│   ├── llm/                             # base.py, factory.py, mock/ollama/openai providers
│   ├── tools/                           # interfaces.py, registry.py, calculator.py, enterprise.py
│   ├── core/                            # config.py, logging.py, security.py, evaluation.py, ingestion.py, export.py
│   ├── models/requests.py               # Pydantic request, response, timeline & tool schemas
│   └── memory/                          # conversation.py (SQLite store) & checkpointer.py (LangGraph)
├── frontend/app.py                      # Streamlit Orchestration Command Center
├── data/
│   ├── knowledge_base/                  # Tracked sample enterprise knowledge files
│   ├── uploads/                         # Gitignored local user-uploaded documents (auto-created)
│   └── outputs/                         # Gitignored authorized agent report outputs (auto-created)
├── tests/                               # 26 unit, integration, and Streamlit AppTest tests
├── docs/                                # system-design.md, agent-workflow.md, ADR-001
├── scripts/                             # run_demo.py, dev.sh
├── .github/workflows/ci.yml             # Ruff, MyPy, Pytest CI
├── .env.example
├── .gitignore
├── pyproject.toml
└── uv.lock
```

---

## 7. Quickstart (Local Mac · Python 3.12 + `uv`)

### 1. Install & Configure
```bash
cd enterprise-agentic-ai-platform
uv python install 3.12
uv sync
cp .env.example .env
```

- **Default (`mock`):** Ready out of the box with `LLM_PROVIDER=mock` (₹0, no API key needed).
- **OpenAI (`gpt-4o-mini` / `gpt-4o`):** Set in `.env`:
  ```env
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sk-your-key-here
  OPENAI_MODEL=gpt-4o-mini
  ```
- **Local Ollama (16 GB Apple Silicon):** Pull a quantized 3B model and set `LLM_PROVIDER=ollama`:
  ```bash
  ollama pull qwen2.5:3b
  ```

### 2. Run Backend & Frontend (Two Terminals)
```bash
# Terminal 1 — FastAPI Gateway (http://127.0.0.1:8000/docs)
uv run uvicorn eaap.main:app --reload --app-dir src

# Terminal 2 — Streamlit Command Center (http://localhost:8501)
uv run streamlit run frontend/app.py
```

### 3. CLI Acceptance Demo
```bash
uv run python scripts/run_demo.py
```

---

## 8. API Contract

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness, SQLite ping, available LLM providers, registered tools |
| `POST` | `/api/v1/agent/run` | Start multi-agent workflow (returns full state or `awaiting_approval`) |
| `POST` | `/api/v1/agent/run/stream` | Start workflow and stream real-time per-agent SSE events |
| `GET` | `/api/v1/agent/{id}` | Retrieve execution state, timeline, evaluation, and audit trail |
| `POST` | `/api/v1/agent/{id}/approve` | Approve paused action and resume from SQLite checkpoint |
| `POST` | `/api/v1/agent/{id}/approve/stream` | Approve and stream `Executor -> Reviewer -> Finalizer` SSE updates |
| `POST` | `/api/v1/agent/{id}/reject` | Reject sensitive write and finalize safely |
| `POST` | `/api/v1/agent/{id}/reject/stream` | Reject and stream finalization SSE updates |
| `GET` | `/api/v1/agent/{id}/export` | Export report as `?format=pdf`, `docx`, or `md` |
| `GET` | `/api/v1/conversations/{id}` | Retrieve conversation turns and linked executions |
| `GET` | `/api/v1/executions` | List recent workflow runs |
| `GET` | `/api/v1/tools` | Inspect allowlisted tools and MCP schemas |
| `GET` | `/api/v1/knowledge` | List built-in and local uploaded documents |
| `POST` | `/api/v1/knowledge/upload` | Upload PDF/DOCX/DOC/MD/TXT/CSV/JSON into gitignored `data/uploads/` |

---

## 9. Quality Checks & Tests

```bash
uv run ruff check src tests frontend scripts
uv run mypy src
uv run pytest --cov=eaap --cov-report=term-missing
```

---

## 10. Architecture Documentation
- [System Design (8 Layers)](docs/architecture/system-design.md)
- [Agent Workflow & State Machine](docs/architecture/agent-workflow.md)
- [ADR 001: Local-First Architecture](docs/adr/001-local-first-architecture.md)
