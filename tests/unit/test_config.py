"""Unit tests for configuration loading and secret isolation."""

from __future__ import annotations

from pathlib import Path

from eaap.core.config import Settings, clear_settings_cache, get_settings


def test_settings_defaults(monkeypatch, tmp_path: Path) -> None:
    clear_settings_cache()
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    settings = Settings.from_env(env_file=tmp_path / "missing.env")
    assert settings.llm_provider == "mock"
    assert settings.sqlite_db_path.endswith("test.db")
    assert settings.openai_api_key is None


def test_settings_secret_str_never_exposed_in_repr(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value-123456")
    settings = Settings.from_env(env_file=tmp_path / "missing.env")
    assert "sk-super-secret-value-123456" not in repr(settings)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-super-secret-value-123456"


def test_get_settings_cache_reset(monkeypatch) -> None:
    clear_settings_cache()
    monkeypatch.setenv("APP_NAME", "Custom EAAP")
    s1 = get_settings()
    assert s1.app_name == "Custom EAAP"
    clear_settings_cache()
    monkeypatch.setenv("APP_NAME", "Reloaded EAAP")
    s2 = get_settings()
    assert s2.app_name == "Reloaded EAAP"
    clear_settings_cache()
