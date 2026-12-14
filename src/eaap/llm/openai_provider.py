"""OpenAI LLM provider adapter using the official AsyncOpenAI client."""

from __future__ import annotations

import time
from typing import Any

from openai import AsyncOpenAI

from eaap.core.security import sanitize_error
from eaap.llm.base import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMMessage,
    LLMProviderError,
    LLMResponse,
)


class OpenAILLMProvider(BaseLLMProvider):
    """Adapter for OpenAI chat completions implementing `BaseLLMProvider`."""

    provider_name = "openai"

    def __init__(self, api_key: str | None, model_name: str = "gpt-4o-mini") -> None:
        self._api_key = (api_key or "").strip()
        self.model_name = model_name or "gpt-4o-mini"

    def _get_client(self) -> AsyncOpenAI:
        if not self._api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY in .env "
                "or switch provider to 'mock' or 'ollama'."
            )
        return AsyncOpenAI(api_key=self._api_key)

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        client = self._get_client()
        start = time.perf_counter()
        payload_messages: list[dict[str, str]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": payload_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await client.chat.completions.create(**kwargs)
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"OpenAI completion failed: {sanitize_error(exc, extra_secrets=[self._api_key])}"
            ) from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        choice_text = (response.choices[0].message.content or "") if response.choices else ""
        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)

        return LLMResponse(
            content=choice_text,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=elapsed_ms,
            raw_metadata={
                "finish_reason": response.choices[0].finish_reason if response.choices else None
            },
        )

    async def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "status": "ok" if bool(self._api_key) else "unconfigured",
        }
