"""FastAPI dependency accessors backed by app state."""

from __future__ import annotations

from fastapi import Request

from eaap.core.config import Settings
from eaap.graph.workflow import EAAPOrchestrator
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.tools.registry import ToolRegistry


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_memory_store(request: Request) -> SQLiteMemoryStore:
    store: SQLiteMemoryStore = request.app.state.store
    return store


def get_tool_registry(request: Request) -> ToolRegistry:
    registry: ToolRegistry = request.app.state.registry
    return registry


def get_orchestrator(request: Request) -> EAAPOrchestrator:
    orchestrator: EAAPOrchestrator = request.app.state.orchestrator
    return orchestrator
