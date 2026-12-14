"""Shared pytest fixtures for EAAP test suite."""

from __future__ import annotations

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Force AnyIO async tests to run on standard asyncio without requiring trio."""
    return "asyncio"
