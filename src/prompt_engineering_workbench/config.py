"""Validated application settings."""

import os

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from prompt_engineering_workbench.exceptions import ConfigurationError

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"
DEFAULT_TIMEOUT_SECONDS = 60.0


class Settings(BaseModel):
    """Immutable DeepSeek connection settings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    api_key: str = Field(min_length=1, repr=False)
    model: str = Field(default=DEFAULT_DEEPSEEK_MODEL, min_length=1)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    base_url: str = DEEPSEEK_BASE_URL

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Require the single supported DeepSeek API endpoint."""
        if value != DEEPSEEK_BASE_URL:
            raise ValueError("base_url must use the fixed DeepSeek API endpoint")
        return value


def load_settings() -> Settings:
    """Load and validate DeepSeek settings from the process environment."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if api_key is None or not api_key.strip():
        raise ConfigurationError("DEEPSEEK_API_KEY is required.")

    model = os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
    if not model.strip():
        raise ConfigurationError("DEEPSEEK_MODEL must not be blank.")

    timeout_seconds = os.environ.get(
        "DEEPSEEK_TIMEOUT_SECONDS",
        str(DEFAULT_TIMEOUT_SECONDS),
    )

    try:
        return Settings(
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            base_url=DEEPSEEK_BASE_URL,
        )
    except ValidationError:
        raise ConfigurationError(
            "DEEPSEEK_TIMEOUT_SECONDS must be a positive number."
        ) from None
