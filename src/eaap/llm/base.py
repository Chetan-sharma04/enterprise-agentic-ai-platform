"""Abstract LLM provider contract and common errors/models."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMProviderError(RuntimeError):
    """Base error raised by LLM provider implementations."""


class LLMConfigurationError(LLMProviderError):
    """Raised when a provider lacks required credentials or configuration."""


class LLMMessage(BaseModel):
    """Provider-agnostic chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Standardized response object returned by every LLM provider."""

    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class BaseLLMProvider(ABC):
    """Common interface implemented by Mock, OpenAI, and Ollama providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a completion from a list of chat messages."""

    async def health_check(self) -> dict[str, Any]:
        """Return lightweight readiness info for the configured provider."""
        return {"provider": self.provider_name, "model": self.model_name, "status": "ok"}

    @staticmethod
    def parse_json_payload(raw_text: str) -> dict[str, Any]:
        """Extract JSON object from plain or Markdown-fenced model output."""
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1)
        else:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                cleaned = cleaned[start : end + 1]
        data: dict[str, Any] = json.loads(cleaned)
        return data
