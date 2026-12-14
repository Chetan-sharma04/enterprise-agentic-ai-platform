"""Ollama local LLM provider adapter for zero-cost Apple Silicon inference."""

from __future__ import annotations

import time
from typing import Any

import httpx

from eaap.core.security import sanitize_error
from eaap.llm.base import BaseLLMProvider, LLMMessage, LLMProviderError, LLMResponse


class OllamaLLMProvider(BaseLLMProvider):
    """Adapter calling Ollama's local `/api/chat` REST API via httpx."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5:3b",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or "qwen2.5:3b"
        self.timeout_seconds = timeout_seconds

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        start = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.ConnectError as exc:
            raise LLMProviderError(
                f"Ollama service unreachable at {self.base_url}. "
                "Start Ollama locally or switch LLM_PROVIDER to 'mock'."
            ) from exc
        except Exception as exc:
            raise LLMProviderError(f"Ollama completion failed: {sanitize_error(exc)}") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        content = str((data.get("message") or {}).get("content") or "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=elapsed_ms,
            raw_metadata={"done_reason": data.get("done_reason")},
        )

    async def health_check(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                return {"provider": self.provider_name, "model": self.model_name, "status": "ok"}
        except Exception:
            return {
                "provider": self.provider_name,
                "model": self.model_name,
                "status": "unreachable",
            }
