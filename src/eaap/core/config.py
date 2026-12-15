"""Environment-driven application configuration with secret isolation."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Typed platform configuration loaded from environment variables and `.env`."""

    app_name: str = Field(default="Enterprise Agentic AI Platform")
    app_env: Literal["development", "staging", "production"] = Field(default="development")
    debug: bool = Field(default=True)
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)

    llm_provider: Literal["mock", "openai", "ollama"] = Field(default="mock")
    openai_api_key: SecretStr | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="qwen2.5:3b")

    database_url: str = Field(default="sqlite:///./data/eaap.db")
    knowledge_base_dir: Path = Field(default=Path("./data/knowledge_base"))
    uploads_dir: Path = Field(default=Path("./data/uploads"))
    workspace_output_dir: Path = Field(default=Path("./data/outputs"))

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")
    max_retries: int = Field(default=2, ge=0, le=5)
    tool_timeout_seconds: float = Field(default=10.0, gt=0.1, le=120.0)
    eaap_api_base_url: str = Field(default="http://127.0.0.1:8000")

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return str(value).strip().upper()

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        return str(value).strip().lower()

    @property
    def sqlite_db_path(self) -> str:
        """Resolve SQLite filesystem path or `:memory:` from `database_url`."""
        url = self.database_url.strip()
        if url == "sqlite:///:memory:":
            return ":memory:"
        if url.startswith("sqlite:///"):
            return url[len("sqlite:///") :]
        return url

    def ensure_local_directories(self) -> None:
        """Create local runtime directories for SQLite and sandboxed outputs."""
        db_path = self.sqlite_db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.workspace_output_dir.mkdir(parents=True, exist_ok=True)
        self.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> Settings:
        """Load settings from `.env` (if present) and OS environment variables."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        raw_key = os.getenv("OPENAI_API_KEY", "").strip()
        return cls(
            app_name=os.getenv("APP_NAME", "Enterprise Agentic AI Platform"),
            app_env=os.getenv("APP_ENV", "development"),  # type: ignore[arg-type]
            debug=_parse_bool(os.getenv("DEBUG"), True),
            api_host=os.getenv("API_HOST", "127.0.0.1"),
            api_port=int(os.getenv("API_PORT", "8000")),
            llm_provider=os.getenv("LLM_PROVIDER", "mock"),  # type: ignore[arg-type]
            openai_api_key=SecretStr(raw_key) if raw_key else None,
            openai_model=os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini",
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "").strip() or "qwen2.5:3b",
            database_url=os.getenv("DATABASE_URL", "sqlite:///./data/eaap.db"),
            knowledge_base_dir=Path(os.getenv("KNOWLEDGE_BASE_DIR", "./data/knowledge_base")),
            uploads_dir=Path(os.getenv("UPLOADS_DIR", "./data/uploads")),
            workspace_output_dir=Path(os.getenv("WORKSPACE_OUTPUT_DIR", "./data/outputs")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),  # type: ignore[arg-type]
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "10.0")),
            eaap_api_base_url=os.getenv("EAAP_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings.from_env()


def clear_settings_cache() -> None:
    """Reset the cached settings instance (primarily for testing)."""
    get_settings.cache_clear()
