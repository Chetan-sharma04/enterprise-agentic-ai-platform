"""Factory for instantiating configured LLM providers independently of orchestration."""

from __future__ import annotations

from eaap.core.config import Settings, get_settings
from eaap.llm.base import BaseLLMProvider, LLMConfigurationError
from eaap.llm.mock_provider import MockLLMProvider
from eaap.llm.ollama_provider import OllamaLLMProvider
from eaap.llm.openai_provider import OpenAILLMProvider


class LLMProviderFactory:
    """Resolve and instantiate `BaseLLMProvider` implementations from configuration."""

    SUPPORTED_PROVIDERS: tuple[str, ...] = ("mock", "ollama", "openai")

    @classmethod
    def create(
        cls,
        provider: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
    ) -> BaseLLMProvider:
        cfg = settings or get_settings()
        selected = (provider or cfg.llm_provider).strip().lower()

        if selected == "mock":
            return MockLLMProvider(model_name=model or "eaap-mock-v1")
        if selected == "openai":
            secret = cfg.openai_api_key.get_secret_value() if cfg.openai_api_key else None
            return OpenAILLMProvider(
                api_key=secret,
                model_name=model or cfg.openai_model,
            )
        if selected == "ollama":
            return OllamaLLMProvider(
                base_url=cfg.ollama_base_url,
                model_name=model or cfg.ollama_model,
            )

        raise LLMConfigurationError(
            f"Unsupported LLM provider '{selected}'. Supported: {list(cls.SUPPORTED_PROVIDERS)}"
        )

    @classmethod
    def list_providers(cls) -> list[str]:
        """Return supported provider identifiers."""
        return list(cls.SUPPORTED_PROVIDERS)
