"""UI behavior tests using Streamlit AppTest against mocked API responses."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[2] / "frontend" / "app.py")


class _MockResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> object:
        return self._payload


def test_streamlit_onboarding_and_default_provider(monkeypatch) -> None:
    def fake_request(self: httpx.Client, method: str, url: str, **kwargs: object) -> _MockResponse:
        if url.endswith("/health"):
            return _MockResponse(
                200,
                {
                    "status": "ok",
                    "default_provider": "openai",
                    "available_providers": ["mock", "ollama", "openai"],
                },
            )
        if "/api/v1/executions" in url:
            return _MockResponse(200, [])
        if url.endswith("/api/v1/knowledge"):
            return _MockResponse(
                200,
                [
                    {
                        "filename": "manufacturing_rag_guide.md",
                        "extension": ".md",
                        "size_bytes": 2400,
                    }
                ],
            )
        if url.endswith("/api/v1/tools"):
            return _MockResponse(
                200,
                [
                    {
                        "name": "save_report",
                        "permission_level": "write_restricted",
                        "requires_approval": True,
                        "timeout_seconds": 10.0,
                        "description": "Save report",
                    }
                ],
            )
        return _MockResponse(404, {"detail": "Not found"})

    with patch.object(httpx.Client, "request", fake_request):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception
        assert at.session_state["selected_provider"] == "openai"
        assert len(at.echarts_chart) >= 1
        assert len(at.pills) == 1
        assert len(at.chat_input) == 1
