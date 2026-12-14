"""FastAPI application factory and Uvicorn entrypoint for EAAP."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from eaap import __version__
from eaap.api.routes import agents, health
from eaap.core.config import Settings, get_settings
from eaap.core.logging import configure_logging, get_logger
from eaap.graph.workflow import EAAPOrchestrator
from eaap.memory.conversation import SQLiteMemoryStore
from eaap.tools.enterprise import build_default_tool_registry

logger = get_logger("main")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_local_directories()
        configure_logging(cfg.log_level)

        store = SQLiteMemoryStore(cfg.sqlite_db_path)
        registry = build_default_tool_registry(cfg, store)
        orchestrator = EAAPOrchestrator(settings=cfg, store=store, registry=registry)

        application.state.settings = cfg
        application.state.store = store
        application.state.registry = registry
        application.state.orchestrator = orchestrator

        logger.info(
            "EAAP gateway initialized",
            extra={
                "event": "startup",
                "provider": cfg.llm_provider,
                "status": "ready",
            },
        )
        try:
            yield
        finally:
            store.close()
            logger.info("EAAP gateway shut down", extra={"event": "shutdown"})

    application = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "Enterprise Agentic AI Platform (EAAP) — local-first LangGraph multi-agent "
            "orchestration API with pluggable LLM providers, allowlisted tools, and HITL gates."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(agents.router)
    return application


app = create_app()
