# ADR 001: Local-First, Provider-Independent Architecture (₹0 Infrastructure Baseline)

- **Status:** Accepted
- **Date:** 2026-12-14
- **Context:** Enterprise Agentic AI Platform (EAAP) — Phase 1 (v0.1) Local-First Foundation

## Context
Building a credible, production-grade multi-agent platform typically introduces immediate cloud dependencies (managed vector stores, hosted databases, Kubernetes clusters, mandatory LLM API keys). For local engineering velocity, deterministic automated testing, and a ₹0 infrastructure budget on an Apple Silicon Mac (16 GB RAM), the Phase 1 (v0.1) platform needs full architectural rigor without cloud lock-in or mandatory API spend.

## Decision
1. **Local-First Runtime Stack:**
   - **API Gateway:** FastAPI + Uvicorn running locally on `127.0.0.1:8000`.
   - **Orchestration:** LangGraph `StateGraph` with explicit typed `AgentState`, conditional routing, retry edges, and human-in-the-loop (HITL) pause/resume.
   - **Persistence & Memory:** Embedded SQLite (`sqlite:///./data/eaap.db`) storing conversations, execution states, long-term distilled memories, audit events, and LangGraph graph checkpoints — zero external database servers required in Phase 1 (v0.1).
   - **UI:** Streamlit client communicating strictly over HTTP REST endpoints (zero embedded orchestration logic).
   - **Package & Environment Management:** `uv` pinning Python `3.12` and deterministic lockfile resolution (`uv.lock`).

2. **Provider-Independent LLM Abstraction (`BaseLLMProvider`):**
   - **Mock Provider (`mock`):** Deterministic, role-aware local provider used for zero-cost development and reproducible CI tests.
   - **Ollama Adapter (`ollama`):** Native local inference via `http://localhost:11434`, defaulting to a memory-conscious quantized 3B model (`qwen2.5:3b`) suitable for 16 GB Apple Silicon unified memory.
   - **OpenAI Adapter (`openai`):** Drop-in cloud reasoning adapter enabled purely through `.env` configuration.

3. **Design Interfaces First, Defer Heavy Infrastructure:**
   - Phase 1 (v0.1) implements typed interfaces for **MCP tool export** (`to_mcp_tool()` / `MCPToolProviderProtocol`) and **RAG retrieval** (`BaseDocumentRetriever` / `LocalDocumentRetriever`) rather than deploying standalone MCP servers, PostgreSQL/pgvector, Redis, Docker Compose, or Kubernetes prematurely.

## Consequences
- **Positive:**
  - Entire platform boots locally in seconds with ₹0 recurring cost.
  - CI pipeline (`pytest`, `ruff`, `mypy`) runs deterministically offline using the `mock` provider and `respx` HTTP mocks.
  - Clean abstraction boundaries allow swapping `SQLiteMemoryStore` -> PostgreSQL/pgvector and `MockLLMProvider` -> `Ollama`/`OpenAI` without modifying agent or graph logic.
- **Trade-offs:**
  - SQLite single-writer semantics suit single-node local workloads; multi-replica horizontal scaling in Phase 2 requires migrating to PostgreSQL and Redis.
  - Local keyword document search is less semantically expressive than hybrid dense+sparse pgvector retrieval planned for Phase 2.
