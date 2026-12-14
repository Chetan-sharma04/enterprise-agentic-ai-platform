"""Health and readiness check endpoints."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from eaap.api.dependencies import get_app_settings, get_memory_store, get_tool_registry
from eaap.core.config import Settings
from eaap.llm.factory import LLMProviderFactory
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.models.requests import HealthResponse
from eaap.tools.registry import ToolRegistry

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_app_settings),
    store: SQLiteMemoryStore = Depends(get_memory_store),
    registry: ToolRegistry = Depends(get_tool_registry),
) -> HealthResponse:
    """Return service readiness without exposing sensitive credentials."""
    db_ok = store.ping()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        default_provider=settings.llm_provider,
        available_providers=LLMProviderFactory.list_providers(),
        database_status="connected" if db_ok else "error",
        tools_registered=registry.list_names(),
        timestamp=datetime.now(UTC),
    )
