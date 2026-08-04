"""Tests for core experiment contracts."""

import json
from collections.abc import Callable

import pytest
from pydantic import BaseModel, ValidationError

from prompt_engineering_workbench.models import (
    AblationSettings,
    ConversationMessage,
    EnvironmentName,
    ExperimentConfig,
    ExperimentResult,
    ExperimentVariant,
    MessageRole,
    ToolCallRecord,
    ToolDefinition,
    ToolParameter,
    TrajectoryStep,
)


def make_experiment_config(**overrides: object) -> ExperimentConfig:
    """Build a valid experiment configuration with optional overrides."""
    values: dict[str, object] = {
        "experiment_id": "experiment-1",
        "variant": ExperimentVariant.BASELINE,
        "environment": EnvironmentName.AIRLINE,
        "task_ids": ["task-1"],
    }
    values.update(overrides)
    return ExperimentConfig.model_validate(values)


def make_message(**overrides: object) -> ConversationMessage:
    """Build a valid conversation message with optional overrides."""
    values: dict[str, object] = {
        "role": MessageRole.USER,
        "content": "hello",
    }
    values.update(overrides)
    return ConversationMessage.model_validate(values)


def test_experiment_variant_values_are_exact() -> None:
    assert [variant.value for variant in ExperimentVariant] == [
        "baseline",
        "tone_trump",
        "tone_casual",
        "wiki_random",
        "no_tool_desc",
        "all_ablations",
    ]


def test_environment_values_are_exact() -> None:
    assert [environment.value for environment in EnvironmentName] == [
        "airline",
        "retail",
    ]


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        (ExperimentVariant.BASELINE, (False, False, False)),
        (ExperimentVariant.TONE_TRUMP, (True, False, False)),
        (ExperimentVariant.TONE_CASUAL, (True, False, False)),
        (ExperimentVariant.WIKI_RANDOM, (False, True, False)),
        (ExperimentVariant.NO_TOOL_DESC, (False, False, True)),
        (ExperimentVariant.ALL_ABLATIONS, (True, True, True)),
    ],
)
def test_ablation_mapping(
    variant: ExperimentVariant,
    expected: tuple[bool, bool, bool],
) -> None:
    settings = AblationSettings.for_variant(variant)

    assert (
        settings.modify_tone,
        settings.randomize_wiki,
        settings.remove_tool_descriptions,
    ) == expected


def test_experiment_config_deduplicates_task_ids_in_order() -> None:
    task_ids = ["task-1", "task-1", "task-2"]
    original = task_ids.copy()

    config = make_experiment_config(task_ids=task_ids)

    assert config.task_ids == ["task-1", "task-2"]
    assert task_ids == original
    assert config.task_ids is not task_ids


def test_experiment_config_rejects_blank_task_id() -> None:
    with pytest.raises(ValidationError):
        make_experiment_config(task_ids=["task-1", "   "])


def test_experiment_config_rejects_empty_task_list() -> None:
    with pytest.raises(ValidationError):
        make_experiment_config(task_ids=[])


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_steps": 0},
        {"concurrency": 0},
        {"seed": -1},
    ],
)
def test_experiment_config_rejects_invalid_numeric_limits(
    overrides: dict[str, int],
) -> None:
    with pytest.raises(ValidationError):
        make_experiment_config(**overrides)


def test_tool_definition_rejects_duplicate_parameter_names() -> None:
    parameter = ToolParameter(name="query", type="string")

    with pytest.raises(ValidationError):
        ToolDefinition(
            name="search",
            description="Search records",
            parameters=[parameter, parameter],
        )


def test_tool_definition_preserves_parameter_order() -> None:
    parameters = [
        ToolParameter(name="first", type="string"),
        ToolParameter(name="second", type="integer"),
    ]

    tool = ToolDefinition(
        name="ordered",
        description="Ordered parameters",
        parameters=parameters,
    )

    assert [parameter.name for parameter in tool.parameters] == ["first", "second"]


def test_no_tool_description_is_valid() -> None:
    tool = ToolDefinition(
        name="search",
        description=None,
        parameters=[],
    )

    assert tool.description is None


@pytest.mark.parametrize(
    "role",
    [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT],
)
def test_non_tool_message_requires_content(role: MessageRole) -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(role=role)


def test_tool_message_requires_tool_call_id() -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(role=MessageRole.TOOL, content="result")


def test_non_tool_message_rejects_tool_call_id() -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="answer",
            tool_call_id="call-1",
        )


def test_tool_call_record_rejects_result_and_error_together() -> None:
    with pytest.raises(ValidationError):
        ToolCallRecord(
            call_id="call-1",
            tool_name="search",
            arguments={},
            result="success",
            error="failure",
        )


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), float("-inf")])
def test_experiment_result_rejects_non_finite_reward(reward: float) -> None:
    with pytest.raises(ValidationError):
        ExperimentResult(
            experiment_id="experiment-1",
            variant=ExperimentVariant.BASELINE,
            environment=EnvironmentName.AIRLINE,
            task_id="task-1",
            reward=reward,
            completed=False,
            steps=[],
        )


def model_factories() -> list[Callable[..., BaseModel]]:
    """Return factories for every Pydantic model in this module."""
    message = make_message()
    return [
        lambda **extra: ToolParameter(name="value", type="string", **extra),
        lambda **extra: ToolDefinition(
            name="tool",
            description=None,
            parameters=[],
            **extra,
        ),
        lambda **extra: ConversationMessage(
            role=MessageRole.USER,
            content="hello",
            **extra,
        ),
        lambda **extra: AblationSettings(**extra),
        lambda **extra: make_experiment_config(**extra),
        lambda **extra: ToolCallRecord(
            call_id="call-1",
            tool_name="tool",
            arguments={},
            **extra,
        ),
        lambda **extra: TrajectoryStep(
            step_index=0,
            messages=[message],
            tool_calls=[],
            **extra,
        ),
        lambda **extra: ExperimentResult(
            experiment_id="experiment-1",
            variant=ExperimentVariant.BASELINE,
            environment=EnvironmentName.AIRLINE,
            task_id="task-1",
            reward=0.0,
            completed=False,
            steps=[],
            **extra,
        ),
    ]


@pytest.mark.parametrize("factory", model_factories())
def test_all_models_reject_unknown_fields(
    factory: Callable[..., BaseModel],
) -> None:
    with pytest.raises(ValidationError):
        factory(unexpected=True)


def test_experiment_config_ablations_match_variant() -> None:
    config = make_experiment_config(variant=ExperimentVariant.ALL_ABLATIONS)

    assert config.ablations == AblationSettings(
        modify_tone=True,
        randomize_wiki=True,
        remove_tool_descriptions=True,
    )


def test_complete_experiment_result_serializes_to_json() -> None:
    tool_call = ToolCallRecord(
        call_id="call-1",
        tool_name="lookup",
        arguments={"record_id": 42},
        result="found",
    )
    step = TrajectoryStep(
        step_index=0,
        messages=[
            ConversationMessage(role=MessageRole.SYSTEM, content="Be precise."),
            ConversationMessage(role=MessageRole.USER, content="Find record 42."),
            ConversationMessage(
                role=MessageRole.TOOL,
                content="Record 42",
                tool_call_id="call-1",
                name="lookup",
            ),
        ],
        tool_calls=[tool_call],
    )
    result = ExperimentResult(
        experiment_id="experiment-1",
        variant=ExperimentVariant.NO_TOOL_DESC,
        environment=EnvironmentName.RETAIL,
        task_id="task-42",
        reward=0.75,
        completed=True,
        steps=[step],
        metadata={"source": "offline-test", "attempt": 1},
    )

    payload = result.model_dump(mode="json")
    encoded = json.dumps(payload)

    assert payload["variant"] == "no_tool_desc"
    assert payload["steps"][0]["tool_calls"][0]["arguments"] == {"record_id": 42}
    assert "offline-test" in encoded


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: ToolParameter(name="name", type="string", description="   "),
        lambda: ToolDefinition(name="tool", description="   ", parameters=[]),
        lambda: make_message(name="   "),
        lambda: ToolCallRecord(
            call_id="call-1",
            tool_name="tool",
            arguments={},
            result="   ",
        ),
    ],
)
def test_optional_strings_reject_blank_values(
    model_factory: Callable[[], BaseModel],
) -> None:
    with pytest.raises(ValidationError):
        model_factory()


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: TrajectoryStep(step_index=-1, messages=[make_message()], tool_calls=[]),
        lambda: TrajectoryStep(step_index=0, messages=[], tool_calls=[]),
    ],
)
def test_trajectory_step_rejects_invalid_shape(
    model_factory: Callable[[], TrajectoryStep],
) -> None:
    with pytest.raises(ValidationError):
        model_factory()
