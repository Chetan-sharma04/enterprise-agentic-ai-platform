"""Forward-compatible MCP and RAG interface definitions for Phase 2 expansion."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Normalized document snippet returned by any RAG retriever implementation."""

    document_id: str
    title: str
    source: str
    content: str
    score: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class BaseDocumentRetriever(Protocol):
    """Protocol implemented by Week 1 local search and Phase 2 pgvector RAG."""

    def search(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        """Return ranked document chunks relevant to the query."""


@runtime_checkable
class MCPToolProviderProtocol(Protocol):
    """Protocol for exporting EAAP tools to Model Context Protocol (MCP) servers/clients."""

    def export_mcp_tools(self) -> list[dict[str, Any]]:
        """Return MCP-compliant tool descriptors (`name`, `description`, `inputSchema`)."""
