"""Offline tests for public production runner composition."""

import socket
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import prompt_engineering_workbench as pew
import prompt_engineering_workbench.deepseek_client as deepseek_module
import prompt_engineering_workbench.factory as factory_module


class RecordingCompletions:
    """Return SDK-shaped responses while recording request payloads."""

    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("No SDK responses remaining.")
        return self.responses.pop(0)


class RecordingSDKClient:
    """Minimal closeable OpenAI-compatible SDK client."""

    def __init__(self, responses: list[object]) -> None:
        self.completions = RecordingCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


def make_sdk_response(
    *,
    response_id: str,
    content: str | None = "Production response.",
    tool_calls: list[object] | None = None,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    """Build one SDK-shaped completion response."""
    return SimpleNamespace(
        id=response_id,
        model="deepseek-v4-flash",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    reasoning_content=None,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )


def make_sdk_tool_call() -> SimpleNamespace:
    """Build one SDK-shaped lookup tool call."""
    return SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="lookup",
            arguments='{"query":"status"}',
        ),
    )


def install_sdk(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[object],
) -> tuple[RecordingSDKClient, dict[str, object]]:
    """Replace OpenAI construction with one offline recording SDK."""
    sdk_client = RecordingSDKClient(responses)
    constructor_kwargs: dict[str, object] = {}

    def build_sdk(**kwargs: object) -> RecordingSDKClient:
        constructor_kwargs.update(kwargs)
        return sdk_client

    monkeypatch.setattr(deepseek_module, "OpenAI", build_sdk)
    return sdk_client, constructor_kwargs


def make_task(*, require_tool: bool = False) -> pew.TaskDefinition:
    """Build one task with deterministic production criteria."""
    return pew.TaskDefinition(
        task_id="task-1",
        environment=pew.EnvironmentName.AIRLINE,
        instruction="Return the production response.",
        success_criteria=pew.TaskSuccessCriteria(
            required_response_substrings=("production response",),
            required_tool_names=("lookup",) if require_tool else (),
        ),
    )


def make_bundle(*, with_tool: bool = False) -> pew.PromptBundle:
    """Build one public prompt bundle with optional local lookup."""
    tools: tuple[pew.ToolDefinition, ...] = ()
    if with_tool:
        tools = (
            pew.ToolDefinition(
                name="lookup",
                description="Look up a status.",
                parameters=[
                    pew.ToolParameter(
                        name="query",
                        type="string",
                        required=True,
                    )
                ],
            ),
        )
    return pew.PromptBundle(
        system_prompt="Be precise.",
        wiki_rules=("Follow the task instruction.",),
        tools=tools,
    )


def make_experiment_config(
    variant: pew.ExperimentVariant = pew.ExperimentVariant.BASELINE,
) -> pew.ExperimentConfig:
    """Build one public experiment behavior config."""
    return pew.ExperimentConfig(
        experiment_id="experiment-1",
        variant=variant,
        environment=pew.EnvironmentName.AIRLINE,
        task_ids=["task-1"],
        max_steps=4,
        seed=7,
        concurrency=1,
    )


def test_production_config_defaults_and_secret_safety() -> None:
    api_key = "sensitive-test-key"
    config = pew.PromptExperimentRunnerConfig(
        deepseek_api_key=f"  {api_key}  ",
    )

    assert config.deepseek_api_key.get_secret_value() == api_key
    assert config.deepseek_model == "deepseek-v4-flash"
    assert config.deepseek_timeout_seconds == 60.0
    assert api_key not in repr(config)
    assert api_key not in str(config)


@pytest.mark.parametrize(
    "values",
    [
        {"deepseek_api_key": ""},
        {"deepseek_api_key": "   "},
        {"deepseek_api_key": "key", "deepseek_model": " "},
        {"deepseek_api_key": "key", "deepseek_timeout_seconds": 0.0},
        {"deepseek_api_key": "key", "deepseek_timeout_seconds": "60"},
        {"deepseek_api_key": "key", "unexpected": True},
    ],
)
def test_production_config_rejects_invalid_values(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        pew.PromptExperimentRunnerConfig.model_validate(values)


def test_production_config_is_frozen() -> None:
    config = pew.PromptExperimentRunnerConfig(deepseek_api_key="test-key")

    with pytest.raises(ValidationError):
        config.deepseek_model = "other-model"


def test_production_config_validation_error_does_not_expose_secret() -> None:
    api_key = "sensitive-test-key"

    with pytest.raises(ValidationError) as captured:
        pew.PromptExperimentRunnerConfig(
            deepseek_api_key=api_key,
            deepseek_timeout_seconds=0.0,
        )

    assert api_key not in str(captured.value)


@pytest.mark.parametrize("variant", list(pew.ExperimentVariant))
def test_factory_runner_supports_every_ablation_without_file_side_effects(
    variant: pew.ExperimentVariant,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sdk_client, constructor_kwargs = install_sdk(
        monkeypatch,
        [make_sdk_response(response_id=f"response-{variant.value}")],
    )
    config = pew.PromptExperimentRunnerConfig(
        deepseek_api_key="test-key",
        deepseek_timeout_seconds=12.5,
    )
    runner = pew.create_prompt_experiment_runner(config)
    monkeypatch.chdir(tmp_path)
    before = tuple(tmp_path.rglob("*"))

    result = runner.run(
        bundle=make_bundle(),
        task=make_task(),
        config=make_experiment_config(variant),
    )
    runner.close()
    runner.close()

    assert isinstance(result, pew.ExperimentResult)
    assert result.variant is variant
    assert result.reward == 1.0
    assert result.completed is True
    assert len(sdk_client.completions.calls) == 1
    assert sdk_client.completions.calls[0]["model"] == "deepseek-v4-flash"
    assert sdk_client.completions.calls[0]["messages"][1] == {
        "role": "user",
        "content": "Return the production response.",
    }
    assert constructor_kwargs == {
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "timeout": 12.5,
        "max_retries": 0,
    }
    assert result.metadata["evaluation"]["evaluation_type"] == (
        "deterministic_constraint_satisfaction"
    )
    assert "model" not in result.model_dump(mode="json")
    assert "deepseek_api_key" not in result.model_dump(mode="json")
    assert tuple(tmp_path.rglob("*")) == before
    assert sdk_client.close_calls == 1
    with pytest.raises(pew.PromptExperimentRunnerClosedError):
        runner.run(
            bundle=make_bundle(),
            task=make_task(),
            config=make_experiment_config(variant),
        )


def test_factory_composes_explicit_tools_and_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk_client, _ = install_sdk(
        monkeypatch,
        [
            make_sdk_response(
                response_id="response-tool",
                content=None,
                tool_calls=[make_sdk_tool_call()],
                finish_reason="tool_calls",
            ),
            make_sdk_response(response_id="response-final"),
        ],
    )
    handler_calls: list[dict[str, object]] = []

    def lookup(arguments: dict[str, object]) -> dict[str, object]:
        handler_calls.append(arguments)
        return {"status": "found"}

    bundle = make_bundle(with_tool=True)
    runner = pew.create_prompt_experiment_runner(
        pew.PromptExperimentRunnerConfig(deepseek_api_key="test-key"),
        tools=bundle.tools,
        tool_handlers={"lookup": lookup},
    )

    result = runner.run(
        bundle=bundle,
        task=make_task(require_tool=True),
        config=make_experiment_config(),
    )
    runner.close()

    assert result.reward == 1.0
    assert result.completed is True
    assert handler_calls == [{"query": "status"}]
    assert len(sdk_client.completions.calls) == 2
    assert sdk_client.close_calls == 1


def test_factory_closes_model_client_when_environment_composition_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "sensitive-test-key"
    sdk_client, _ = install_sdk(monkeypatch, [])
    registration_error = pew.ToolRegistrationError("Invalid tool registration.")

    def fail_environment(*args: object, **kwargs: object) -> None:
        raise registration_error

    monkeypatch.setattr(
        factory_module,
        "LocalTaskEnvironmentProvider",
        fail_environment,
    )

    with pytest.raises(pew.ToolRegistrationError) as captured:
        pew.create_prompt_experiment_runner(
            pew.PromptExperimentRunnerConfig(deepseek_api_key=api_key),
        )

    assert captured.value is registration_error
    assert api_key not in str(captured.value)
    assert sdk_client.close_calls == 1


def test_factory_maps_unexpected_model_client_construction_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "sensitive-test-key"
    construction_error = RuntimeError("SENSITIVE SDK CONSTRUCTION DETAIL")

    def fail_model_client(settings: object) -> None:
        raise construction_error

    monkeypatch.setattr(factory_module, "DeepSeekModelClient", fail_model_client)

    with pytest.raises(pew.ModelClientError) as captured:
        pew.create_prompt_experiment_runner(
            pew.PromptExperimentRunnerConfig(deepseek_api_key=api_key),
        )

    assert str(captured.value) == "Prompt experiment model client construction failed."
    assert captured.value.__cause__ is construction_error
    assert api_key not in str(captured.value)
    assert "SENSITIVE" not in str(captured.value)


def test_factory_rejects_invalid_config_type_before_model_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_model_client(settings: object) -> None:
        raise AssertionError("Model client construction is forbidden.")

    monkeypatch.setattr(factory_module, "DeepSeekModelClient", fail_model_client)

    with pytest.raises(pew.ConfigurationError, match="config is invalid"):
        pew.create_prompt_experiment_runner(object())  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def no_network_or_environment_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Prevent accidental external access in every factory test."""
    for name in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)

    def unexpected_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Factory tests must remain offline.")

    monkeypatch.setattr(socket, "create_connection", unexpected_network)
    yield
