"""Tests for core experiment contracts."""

import json
from collections.abc import Callable
from copy import deepcopy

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
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    PromptBundle,
    ReasoningEffort,
    TaskDefinition,
    TaskEvaluation,
    TaskSuccessCriteria,
    ThinkingMode,
    TokenUsage,
    ToolCallRecord,
    ToolChoice,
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


def make_prompt_bundle(**overrides: object) -> PromptBundle:
    """Build valid prompt materials with optional overrides."""
    values: dict[str, object] = {
        "system_prompt": "Be precise.",
        "wiki_rules": ("First rule.",),
        "tools": (),
    }
    values.update(overrides)
    return PromptBundle.model_validate(values)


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
    [MessageRole.SYSTEM, MessageRole.USER],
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
        lambda **extra: PromptBundle(
            system_prompt="Be precise.",
            wiki_rules=("First rule.",),
            tools=(),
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
        lambda **extra: TaskDefinition(
            task_id="task-1",
            environment=EnvironmentName.AIRLINE,
            instruction="Help the user.",
            **extra,
        ),
        lambda **extra: TaskSuccessCriteria(**extra),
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


def make_model_response(
    response_id: str = "response-1",
    content: str = "done",
) -> ModelResponse:
    """Build a valid provider-neutral response for contract tests."""
    return ModelResponse(
        response_id=response_id,
        model="deepseek-v4-flash",
        message=ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=content,
        ),
        finish_reason="stop",
        usage=TokenUsage(
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
        ),
    )


def test_thinking_mode_values_are_exact() -> None:
    assert [mode.value for mode in ThinkingMode] == ["enabled", "disabled"]


def test_reasoning_effort_values_are_exact() -> None:
    assert [effort.value for effort in ReasoningEffort] == ["high", "max"]


def test_tool_choice_values_are_exact() -> None:
    assert [choice.value for choice in ToolChoice] == ["none", "auto", "required"]


def test_assistant_text_message_is_valid() -> None:
    message = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="answer",
    )

    assert message.content == "answer"


def test_assistant_reasoning_only_message_is_valid() -> None:
    message = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content="private reasoning",
    )

    assert message.content is None
    assert message.reasoning_content == "private reasoning"


def test_assistant_tool_call_only_message_is_valid() -> None:
    tool_call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json='{"record_id": 1}',
    )
    message = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[tool_call],
    )

    assert message.content == ""
    assert message.tool_calls == [tool_call]


def test_assistant_message_rejects_missing_content_and_calls() -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(role=MessageRole.ASSISTANT)


@pytest.mark.parametrize("role", [MessageRole.SYSTEM, MessageRole.USER])
def test_system_and_user_reject_reasoning_content(role: MessageRole) -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(
            role=role,
            content="content",
            reasoning_content="reasoning",
        )


@pytest.mark.parametrize("role", [MessageRole.SYSTEM, MessageRole.USER])
def test_system_and_user_reject_tool_calls(role: MessageRole) -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(
            role=role,
            content="content",
            tool_calls=[
                ModelToolCall(
                    call_id="call-1",
                    tool_name="lookup",
                    arguments_json="{}",
                )
            ],
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"reasoning_content": "reasoning"},
        {
            "tool_calls": [
                ModelToolCall(
                    call_id="call-1",
                    tool_name="lookup",
                    arguments_json="{}",
                )
            ]
        },
    ],
)
def test_tool_message_rejects_assistant_fields(extra: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(
            role=MessageRole.TOOL,
            content="result",
            tool_call_id="call-1",
            **extra,
        )


def test_assistant_rejects_duplicate_tool_call_ids() -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[
                ModelToolCall(
                    call_id="call-1",
                    tool_name="first",
                    arguments_json="{}",
                ),
                ModelToolCall(
                    call_id="call-1",
                    tool_name="second",
                    arguments_json="not-json",
                ),
            ],
        )


def test_model_tool_call_preserves_unparsed_arguments() -> None:
    tool_call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json="  not-valid-json  ",
    )

    assert tool_call.arguments_json == "  not-valid-json  "


def test_model_request_rejects_empty_messages() -> None:
    with pytest.raises(ValidationError):
        ModelRequest(messages=[])


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_model_request_rejects_invalid_max_tokens(max_tokens: int) -> None:
    with pytest.raises(ValidationError):
        ModelRequest(messages=[make_message()], max_tokens=max_tokens)


def test_disabled_thinking_rejects_reasoning_effort() -> None:
    with pytest.raises(ValidationError):
        ModelRequest(
            messages=[make_message()],
            thinking=ThinkingMode.DISABLED,
            reasoning_effort=ReasoningEffort.HIGH,
        )


def test_required_tool_choice_requires_tools() -> None:
    with pytest.raises(ValidationError):
        ModelRequest(
            messages=[make_message()],
            tool_choice=ToolChoice.REQUIRED,
        )


def test_model_request_defaults_remain_stable() -> None:
    request = ModelRequest(messages=[make_message()])

    assert request.tools == []
    assert request.thinking is ThinkingMode.ENABLED
    assert request.reasoning_effort is None
    assert request.tool_choice is ToolChoice.AUTO
    assert request.max_tokens is None


@pytest.mark.parametrize(
    "tool_choice",
    [ToolChoice.AUTO, ToolChoice.REQUIRED, ToolChoice.NONE, None],
)
def test_model_request_accepts_supported_tool_choices(
    tool_choice: ToolChoice | None,
) -> None:
    request = ModelRequest(
        messages=[make_message()],
        tools=[ToolDefinition(name="lookup", description=None, parameters=[])],
        tool_choice=tool_choice,
    )

    assert request.tool_choice is tool_choice


def test_model_request_none_tool_choice_serialization_is_explicit() -> None:
    request = ModelRequest(messages=[make_message()], tool_choice=None)
    before = request.model_dump()

    assert before["tool_choice"] is None
    assert "tool_choice" not in request.model_dump(exclude_none=True)
    assert request.model_dump() == before


def test_model_request_rejects_unknown_tool_choice() -> None:
    with pytest.raises(ValidationError):
        ModelRequest(messages=[make_message()], tool_choice="sometimes")


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": -1, "completion_tokens": 0, "total_tokens": 0},
        {"prompt_tokens": 0, "completion_tokens": -1, "total_tokens": 0},
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": -1},
        {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 2},
    ],
)
def test_token_usage_rejects_invalid_counts(usage: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        TokenUsage(**usage)


def test_model_response_requires_assistant_message() -> None:
    with pytest.raises(ValidationError):
        ModelResponse(
            response_id="response-1",
            model="deepseek-v4-flash",
            message=make_message(),
        )


def test_model_response_serializes_completely() -> None:
    response = ModelResponse(
        response_id="response-1",
        model="deepseek-v4-flash",
        message=ConversationMessage(
            role=MessageRole.ASSISTANT,
            reasoning_content="reasoning",
            tool_calls=[
                ModelToolCall(
                    call_id="call-1",
                    tool_name="lookup",
                    arguments_json='{"record_id": 1}',
                )
            ],
        ),
        finish_reason="tool_calls",
        usage=TokenUsage(
            prompt_tokens=4,
            completion_tokens=6,
            total_tokens=10,
        ),
    )

    payload = response.model_dump(mode="json")

    assert json.loads(response.model_dump_json()) == payload
    assert payload["message"]["reasoning_content"] == "reasoning"
    assert payload["usage"]["total_tokens"] == 10


@pytest.mark.parametrize(
    "factory",
    [
        lambda **extra: ModelToolCall(
            call_id="call-1",
            tool_name="lookup",
            arguments_json="{}",
            **extra,
        ),
        lambda **extra: ModelRequest(messages=[make_message()], **extra),
        lambda **extra: TokenUsage(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            **extra,
        ),
        lambda **extra: ModelResponse(
            response_id="response-1",
            model="deepseek-v4-flash",
            message=ConversationMessage(role=MessageRole.ASSISTANT, content="done"),
            **extra,
        ),
    ],
)
def test_new_models_reject_unknown_fields(
    factory: Callable[..., BaseModel],
) -> None:
    with pytest.raises(ValidationError):
        factory(unexpected=True)


def test_valid_prompt_bundle_creation() -> None:
    tool = ToolDefinition(name="lookup", description="Find data", parameters=[])

    bundle = make_prompt_bundle(tools=(tool,))

    assert bundle.system_prompt == "Be precise."
    assert bundle.wiki_rules == ("First rule.",)
    assert bundle.tools == (tool,)


def test_prompt_bundle_strips_system_prompt() -> None:
    bundle = make_prompt_bundle(system_prompt="  Be precise.  ")

    assert bundle.system_prompt == "Be precise."


@pytest.mark.parametrize("system_prompt", ["", "   "])
def test_prompt_bundle_rejects_blank_system_prompt(system_prompt: str) -> None:
    with pytest.raises(ValidationError):
        make_prompt_bundle(system_prompt=system_prompt)


def test_prompt_bundle_strips_wiki_rules_and_preserves_order() -> None:
    bundle = make_prompt_bundle(wiki_rules=("  First rule.  ", "\tSecond rule.\n"))

    assert bundle.wiki_rules == ("First rule.", "Second rule.")


def test_prompt_bundle_preserves_duplicate_wiki_rules() -> None:
    bundle = make_prompt_bundle(wiki_rules=("Repeat.", "Repeat."))

    assert bundle.wiki_rules == ("Repeat.", "Repeat.")


def test_prompt_bundle_rejects_empty_wiki_rules() -> None:
    with pytest.raises(ValidationError):
        make_prompt_bundle(wiki_rules=())


@pytest.mark.parametrize("rule", ["", "   "])
def test_prompt_bundle_rejects_blank_wiki_rule(rule: str) -> None:
    with pytest.raises(ValidationError):
        make_prompt_bundle(wiki_rules=("Valid rule.", rule))


def test_prompt_bundle_allows_empty_tools() -> None:
    assert make_prompt_bundle(tools=()).tools == ()


def test_prompt_bundle_preserves_tool_order() -> None:
    first = ToolDefinition(name="first", description=None, parameters=[])
    second = ToolDefinition(name="second", description=None, parameters=[])

    bundle = make_prompt_bundle(tools=(first, second))

    assert [tool.name for tool in bundle.tools] == ["first", "second"]


def test_prompt_bundle_rejects_duplicate_tool_names() -> None:
    first = ToolDefinition(name="lookup", description=None, parameters=[])
    duplicate = ToolDefinition(name="lookup", description="Duplicate", parameters=[])

    with pytest.raises(ValidationError):
        make_prompt_bundle(tools=(first, duplicate))


def test_prompt_bundle_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        make_prompt_bundle(unexpected=True)


def test_prompt_bundle_is_frozen() -> None:
    bundle = make_prompt_bundle()

    with pytest.raises(ValidationError):
        bundle.system_prompt = "Changed"


def test_prompt_bundle_serialization_has_only_declared_fields() -> None:
    bundle = make_prompt_bundle()

    payload = bundle.model_dump(mode="json")

    assert set(payload) == {"system_prompt", "wiki_rules", "tools"}
    assert "api_key" not in json.dumps(payload).lower()


def test_prompt_bundle_has_no_execution_or_sdk_surface() -> None:
    bundle = make_prompt_bundle()

    assert set(PromptBundle.model_fields) == {
        "system_prompt",
        "wiki_rules",
        "tools",
    }
    assert not hasattr(bundle, "complete")
    assert not hasattr(bundle, "execute")


def test_task_definition_creation_and_exact_serialization() -> None:
    task = TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.AIRLINE,
        instruction="Help the user.",
    )

    assert task.task_id == "task-1"
    assert task.environment is EnvironmentName.AIRLINE
    assert task.instruction == "Help the user."
    assert task.success_criteria is None
    assert task.model_dump(mode="json") == {
        "task_id": "task-1",
        "environment": "airline",
        "instruction": "Help the user.",
    }
    assert set(TaskDefinition.model_fields) == {
        "task_id",
        "environment",
        "instruction",
        "success_criteria",
    }


def test_task_success_criteria_defaults_are_a_valid_final_response_contract() -> None:
    criteria = TaskSuccessCriteria()

    assert criteria.require_final_response is True
    assert criteria.exact_response is None
    assert criteria.required_response_substrings == ()
    assert criteria.forbidden_response_substrings == ()
    assert criteria.required_tool_names == ()
    assert criteria.forbidden_tool_names == ()


def test_task_success_criteria_accepts_combined_contract() -> None:
    criteria = TaskSuccessCriteria(
        require_final_response=True,
        exact_response="  Completed successfully.  ",
        required_response_substrings=("completed", "successfully"),
        required_tool_names=("search",),
        forbidden_tool_names=("delete",),
    )

    assert criteria.exact_response == "Completed successfully."
    assert criteria.required_response_substrings == ("completed", "successfully")


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("exact_response", "   "),
        ("required_response_substrings", ("valid", "\t")),
        ("forbidden_response_substrings", ("\n",)),
        ("required_tool_names", (" ",)),
        ("forbidden_tool_names", ("valid", "")),
    ],
)
def test_task_success_criteria_rejects_blank_strings(
    field_name: str,
    invalid_value: object,
) -> None:
    with pytest.raises(ValidationError):
        TaskSuccessCriteria.model_validate({field_name: invalid_value})


@pytest.mark.parametrize(
    "values",
    [
        {
            "required_response_substrings": ("Python",),
            "forbidden_response_substrings": (" python ",),
        },
        {
            "required_tool_names": ("search",),
            "forbidden_tool_names": ("SEARCH",),
        },
        {
            "exact_response": "Python is supported.",
            "forbidden_response_substrings": (" PYTHON ",),
        },
    ],
)
def test_task_success_criteria_rejects_conflicts(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TaskSuccessCriteria.model_validate(values)


@pytest.mark.parametrize(
    "field_name",
    [
        "required_response_substrings",
        "forbidden_response_substrings",
        "required_tool_names",
        "forbidden_tool_names",
    ],
)
def test_task_success_criteria_rejects_normalized_duplicates(
    field_name: str,
) -> None:
    with pytest.raises(ValidationError):
        TaskSuccessCriteria.model_validate({field_name: ("Python", " python ")})


def test_task_success_criteria_rejects_empty_contract() -> None:
    with pytest.raises(ValidationError):
        TaskSuccessCriteria(require_final_response=False)


def test_task_success_criteria_is_frozen() -> None:
    criteria = TaskSuccessCriteria()

    with pytest.raises(ValidationError):
        criteria.require_final_response = False


def test_task_definition_success_criteria_round_trips() -> None:
    task = TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.RETAIL,
        instruction="Find the order.",
        success_criteria=TaskSuccessCriteria(
            required_response_substrings=("order found",),
            forbidden_response_substrings=("unknown",),
            required_tool_names=("lookup_order",),
        ),
    )

    payload = task.model_dump(mode="json")

    assert payload["success_criteria"] == {
        "require_final_response": True,
        "exact_response": None,
        "required_response_substrings": ["order found"],
        "forbidden_response_substrings": ["unknown"],
        "required_tool_names": ["lookup_order"],
        "forbidden_tool_names": [],
    }
    assert TaskDefinition.model_validate(payload) == task


def test_legacy_task_json_without_success_criteria_round_trips() -> None:
    payload = {
        "task_id": "task-1",
        "environment": "airline",
        "instruction": "Help the user.",
    }

    task = TaskDefinition.model_validate_json(json.dumps(payload))

    assert task.success_criteria is None
    assert task.model_dump(mode="json") == payload


def test_task_definition_strips_only_outer_whitespace() -> None:
    instruction = "  First line.\n  Second  line, unchanged.  \n"

    task = TaskDefinition(
        task_id="  task-7  ",
        environment=EnvironmentName.RETAIL,
        instruction=instruction,
    )

    assert task.task_id == "task-7"
    assert task.instruction == "First line.\n  Second  line, unchanged."


@pytest.mark.parametrize("field_name", ["task_id", "instruction"])
@pytest.mark.parametrize("invalid_value", ["", " ", "\t\n"])
def test_task_definition_rejects_blank_strings(
    field_name: str,
    invalid_value: str,
) -> None:
    values: dict[str, object] = {
        "task_id": "task-1",
        "environment": EnvironmentName.AIRLINE,
        "instruction": "Help the user.",
    }
    values[field_name] = invalid_value

    with pytest.raises(ValidationError):
        TaskDefinition.model_validate(values)


def test_task_definition_rejects_unknown_environment() -> None:
    with pytest.raises(ValidationError):
        TaskDefinition(
            task_id="task-1",
            environment="unknown",
            instruction="Help the user.",
        )


def test_task_definition_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TaskDefinition.model_validate(
            {
                "task_id": "task-1",
                "environment": "airline",
                "instruction": "Help the user.",
                "reward": 1.0,
            }
        )


def test_task_definition_is_frozen() -> None:
    task = TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.AIRLINE,
        instruction="Help the user.",
    )

    with pytest.raises(ValidationError):
        task.instruction = "Changed."


def test_task_definition_has_no_execution_or_scoring_surface() -> None:
    task = TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.AIRLINE,
        instruction="Help the user.",
    )
    payload = task.model_dump_json()

    assert not hasattr(task, "tool_executor")
    assert not hasattr(task, "user_simulator")
    assert not hasattr(task, "reward")
    assert not hasattr(task, "completed")
    assert not hasattr(task, "trajectory")
    assert not hasattr(task, "prompt_bundle")
    assert "api_key" not in payload.lower()
    assert "sdk" not in payload.lower()


def test_task_definition_serialization_is_stable() -> None:
    values = {
        "task_id": "task-1",
        "environment": EnvironmentName.RETAIL,
        "instruction": "Line one.\nLine two.",
    }

    first = TaskDefinition(**values)
    second = TaskDefinition(**values)

    assert first.model_dump_json() == second.model_dump_json()


@pytest.mark.parametrize("reward", [0.0, -2.5, 3.25])
@pytest.mark.parametrize("completed", [True, False])
def test_task_evaluation_accepts_finite_rewards_and_completion_states(
    reward: float,
    completed: bool,
) -> None:
    evaluation = TaskEvaluation(
        reward=reward,
        completed=completed,
        metadata={"source": "offline", "details": {"attempt": 1}},
    )

    assert evaluation.reward == reward
    assert evaluation.completed is completed
    assert evaluation.metadata == {
        "source": "offline",
        "details": {"attempt": 1},
    }


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), float("-inf")])
def test_task_evaluation_rejects_non_finite_reward(reward: float) -> None:
    with pytest.raises(ValidationError):
        TaskEvaluation(reward=reward, completed=False)


def test_task_evaluation_metadata_defaults_are_independent() -> None:
    first = TaskEvaluation(reward=0.0, completed=False)
    second = TaskEvaluation(reward=1.0, completed=True)

    assert first.metadata == {}
    assert second.metadata == {}
    assert first.metadata is not second.metadata
    first.metadata["local"] = True
    assert second.metadata == {}


def test_task_evaluation_preserves_supplied_metadata_without_mutating_input() -> None:
    metadata: dict[str, object] = {"nested": {"values": [1, 2]}}
    before = deepcopy(metadata)

    evaluation = TaskEvaluation(
        reward=0.5,
        completed=True,
        metadata=metadata,
    )

    assert evaluation.metadata == before
    assert metadata == before


def test_task_evaluation_rejects_non_string_metadata_keys() -> None:
    with pytest.raises(ValidationError):
        TaskEvaluation.model_validate(
            {
                "reward": 0.0,
                "completed": False,
                "metadata": {1: "invalid"},
            }
        )


def test_task_evaluation_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TaskEvaluation(
            reward=0.0,
            completed=False,
            unexpected=True,
        )


def test_task_evaluation_is_frozen() -> None:
    evaluation = TaskEvaluation(reward=0.0, completed=False)

    with pytest.raises(ValidationError):
        evaluation.reward = 1.0


def test_task_evaluation_serialization_has_only_declared_fields() -> None:
    evaluation = TaskEvaluation(
        reward=-1.0,
        completed=True,
        metadata={"reason": "verified"},
    )

    payload = evaluation.model_dump(mode="json")
    encoded = json.dumps(payload)

    assert payload == {
        "reward": -1.0,
        "completed": True,
        "metadata": {"reason": "verified"},
    }
    assert set(TaskEvaluation.model_fields) == {
        "reward",
        "completed",
        "metadata",
    }
    for forbidden in ("api_key", "sdk", "messages", "tool_executor"):
        assert forbidden not in encoded.lower()
