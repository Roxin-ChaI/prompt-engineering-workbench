"""Production composition for the public prompt experiment runner."""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from prompt_engineering_workbench.config import (
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    Settings,
)
from prompt_engineering_workbench.deepseek_client import DeepSeekModelClient
from prompt_engineering_workbench.environment import LocalTaskEnvironmentProvider
from prompt_engineering_workbench.evaluation import DeterministicTaskEvaluator
from prompt_engineering_workbench.exceptions import (
    ConfigurationError,
    ModelClientError,
    PromptEngineeringWorkbenchError,
)
from prompt_engineering_workbench.models import ToolDefinition
from prompt_engineering_workbench.runner import PromptExperimentRunner
from prompt_engineering_workbench.tool_executor import ToolHandler
from prompt_engineering_workbench.user_simulator import TaskInstructionUserSimulator

_CONFIG_TYPE_ERROR = "Prompt experiment runner config is invalid."
_MODEL_CONSTRUCTION_ERROR = "Prompt experiment model client construction failed."
_COMPOSITION_ERROR = "Prompt experiment runner composition failed."


class PromptExperimentRunnerConfig(BaseModel):
    """Immutable explicit settings for DeepSeek production composition."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=True,
    )

    deepseek_api_key: SecretStr = Field(repr=False)
    deepseek_model: str = Field(default=DEFAULT_DEEPSEEK_MODEL, min_length=1)
    deepseek_timeout_seconds: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        gt=0,
    )

    @field_validator("deepseek_api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        """Strip and reject blank credentials without exposing their value."""
        api_key = value.get_secret_value().strip()
        if not api_key:
            raise ValueError("deepseek_api_key must not be blank")
        return SecretStr(api_key)


def create_prompt_experiment_runner(
    config: PromptExperimentRunnerConfig,
    *,
    tools: tuple[ToolDefinition, ...] = (),
    tool_handlers: Mapping[str, ToolHandler] | None = None,
) -> PromptExperimentRunner:
    """Create one production runner that owns its DeepSeek model client."""
    if not isinstance(config, PromptExperimentRunnerConfig):
        raise ConfigurationError(_CONFIG_TYPE_ERROR)

    settings = Settings(
        api_key=config.deepseek_api_key.get_secret_value(),
        model=config.deepseek_model,
        timeout_seconds=config.deepseek_timeout_seconds,
    )
    try:
        model_client = DeepSeekModelClient(settings)
    except ModelClientError:
        raise
    except Exception as error:
        raise ModelClientError(_MODEL_CONSTRUCTION_ERROR) from error

    try:
        environment_provider = LocalTaskEnvironmentProvider(
            tools,
            {} if tool_handlers is None else tool_handlers,
        )
        return PromptExperimentRunner(
            model_client,
            environment_provider,
            TaskInstructionUserSimulator(),
            DeterministicTaskEvaluator(),
            owns_model_client=True,
        )
    except PromptEngineeringWorkbenchError:
        model_client.close()
        raise
    except Exception as error:
        model_client.close()
        raise ConfigurationError(_COMPOSITION_ERROR) from error
