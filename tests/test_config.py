"""Tests for validated application settings."""

import pytest
from pydantic import ValidationError

from prompt_engineering_workbench.config import (
    DEEPSEEK_BASE_URL,
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    Settings,
    load_settings,
)
from prompt_engineering_workbench.exceptions import ConfigurationError

_ENVIRONMENT_VARIABLES = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_MODEL",
    "DEEPSEEK_TIMEOUT_SECONDS",
    "DEEPSEEK_BASE_URL",
)


@pytest.fixture(autouse=True)
def clear_deepseek_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading any real DeepSeek configuration."""
    for name in _ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_load_settings_from_valid_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "  test-api-key  ")
    monkeypatch.setenv("DEEPSEEK_MODEL", "  custom-model  ")
    monkeypatch.setenv("DEEPSEEK_TIMEOUT_SECONDS", "12.5")

    settings = load_settings()

    assert settings.api_key == "test-api-key"
    assert settings.model == "custom-model"
    assert settings.timeout_seconds == 12.5
    assert settings.base_url == DEEPSEEK_BASE_URL


def test_load_settings_uses_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-api-key")

    settings = load_settings()

    assert settings.model == DEFAULT_DEEPSEEK_MODEL
    assert settings.timeout_seconds == DEFAULT_TIMEOUT_SECONDS
    assert settings.base_url == "https://api.deepseek.com"


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_load_settings_rejects_missing_or_blank_api_key(
    monkeypatch: pytest.MonkeyPatch,
    api_key: str | None,
) -> None:
    if api_key is not None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", api_key)

    with pytest.raises(ConfigurationError):
        load_settings()


def test_load_settings_rejects_blank_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-api-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "   ")

    with pytest.raises(ConfigurationError):
        load_settings()


@pytest.mark.parametrize("timeout", ["not-a-number", "0", "-1"])
def test_load_settings_rejects_invalid_timeout(
    monkeypatch: pytest.MonkeyPatch,
    timeout: str,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-api-key")
    monkeypatch.setenv("DEEPSEEK_TIMEOUT_SECONDS", timeout)

    with pytest.raises(ConfigurationError):
        load_settings()


def test_settings_rejects_alternate_base_url() -> None:
    with pytest.raises(ValidationError):
        Settings(
            api_key="test-api-key",
            base_url="https://example.invalid",
        )


def test_settings_is_frozen() -> None:
    settings = Settings(api_key="test-api-key")

    with pytest.raises(ValidationError):
        settings.model = "other-model"


def test_settings_repr_hides_api_key() -> None:
    api_key = "sensitive-test-value"

    assert api_key not in repr(Settings(api_key=api_key))


def test_configuration_error_does_not_expose_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "sensitive-test-value"
    monkeypatch.setenv("DEEPSEEK_API_KEY", api_key)
    monkeypatch.setenv("DEEPSEEK_TIMEOUT_SECONDS", "invalid")

    with pytest.raises(ConfigurationError) as exc_info:
        load_settings()

    assert api_key not in str(exc_info.value)


def test_load_settings_reads_environment_each_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "first-test-key")
    first = load_settings()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "second-test-key")
    second = load_settings()

    assert first.api_key == "first-test-key"
    assert second.api_key == "second-test-key"


def test_load_settings_does_not_load_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    (tmp_path / ".env").write_text(
        "DEEPSEEK_API_KEY=dotenv-test-key\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigurationError):
        load_settings()


def test_environment_cannot_override_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-api-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid")

    assert load_settings().base_url == DEEPSEEK_BASE_URL


def test_settings_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Settings(api_key="test-api-key", unexpected=True)
