"""Unit tests for provider-independent LLM adapters."""

from __future__ import annotations

import httpx
import pytest
import respx

from eaap.core.config import Settings
from eaap.llm.base import LLMConfigurationError, LLMMessage, LLMProviderError
from eaap.llm.factory import LLMProviderFactory


@pytest.mark.anyio
async def test_mock_provider_deterministic_planner() -> None:
    provider = LLMProviderFactory.create("mock")
    resp = await provider.generate(
        [
            LLMMessage(role="system", content="[ROLE:PLANNER]"),
            LLMMessage(role="user", content="USER_QUERY: Analyze manufacturing RAG"),
        ],
        json_mode=True,
    )
    parsed = provider.parse_json_payload(resp.content)
    assert resp.provider == "mock"
    assert resp.total_tokens > 0
    assert len(parsed["steps"]) >= 3


@pytest.mark.anyio
async def test_openai_provider_requires_key() -> None:
    settings = Settings(llm_provider="openai", openai_api_key=None)
    provider = LLMProviderFactory.create("openai", settings=settings)
    with pytest.raises(LLMConfigurationError):
        await provider.generate([LLMMessage(role="user", content="Hello")])


@pytest.mark.anyio
@respx.mock
async def test_ollama_provider_success_and_error() -> None:
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Local Qwen response"},
                "prompt_eval_count": 12,
                "eval_count": 8,
                "done_reason": "stop",
            },
        )
    )
    provider = LLMProviderFactory.create("ollama")
    resp = await provider.generate([LLMMessage(role="user", content="Ping")])
    assert resp.provider == "ollama"
    assert resp.content == "Local Qwen response"
    assert resp.total_tokens == 20

    respx.post("http://localhost:11434/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(LLMProviderError, match="unreachable"):
        await provider.generate([LLMMessage(role="user", content="Ping")])


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(LLMConfigurationError):
        LLMProviderFactory.create("unknown-provider")
