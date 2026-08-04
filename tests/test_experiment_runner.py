"""Offline tests for single-task experiment orchestration."""

import builtins
import os
import random
import socket
from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

import prompt_engineering_workbench.experiment_runner as runner_module
from prompt_engineering_workbench.ablation import apply_ablation
from prompt_engineering_workbench.agent_loop import (
    AgentLoopResult,
    AgentTerminationReason,
)
from prompt_engineering_workbench.agent_step import AgentStepResult
from prompt_engineering_workbench.environment import (
    EnvironmentProvider,
    EnvironmentSession,
)
from prompt_engineering_workbench.exceptions import (
    AgentLoopError,
    AgentStepError,
    ExperimentOrchestrationError,
    ExperimentValidationError,
    ModelClientError,
    PromptEngineeringWorkbenchError,
    ToolExecutorError,
)
from prompt_engineering_workbench.experiment_runner import (
    SingleTaskExperimentResult,
    SingleTaskExperimentRunner,
    SingleTaskTerminationReason,
)
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    EnvironmentName,
    ExperimentConfig,
    ExperimentVariant,
    MessageRole,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    PromptBundle,
    TaskDefinition,
    ToolCallRecord,
    ToolDefinition,
    ToolParameter,
    TrajectoryStep,
)
from prompt_engineering_workbench.tool_executor import LocalToolExecutor
from prompt_engineering_workbench.user_simulator import UserSimulator
from tests.fakes.fake_environment import FakeEnvironmentProvider
from tests.fakes.fake_model_client import FakeModelClient
from tests.fakes.fake_tool_executor import FakeToolExecutor
from tests.fakes.fake_user_simulator import FakeUserSimulator

TASK_ID_ERROR = "Single-task experiment requires exactly one matching task ID."
ENVIRONMENT_ERROR = "Experiment environment does not match task environment."
CONCURRENCY_ERROR = "Single-task experiment requires concurrency=1."
SESSION_TASK_ERROR = "Environment provider returned a session for a different task."
TOOLS_ERROR = "Environment tools do not match the prompt bundle."
USER_MESSAGE_ERROR = "User simulator must return a user message."


class RaisingEnvironmentProvider:
    """Environment provider test double that raises one BaseException."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls: list[TaskDefinition] = []

    def open(
        self,
        task: TaskDefinition,
    ) -> EnvironmentSession:
        """Record task and raise the configured exception."""
        self.calls.append(task)
        raise self.error


class RaisingUserSimulator:
    """User simulator test double that raises at one configured stage."""

    def __init__(
        self,
        error: BaseException,
        *,
        stage: str,
        initial_message: ConversationMessage | None = None,
    ) -> None:
        self.error = error
        self.stage = stage
        self.initial_message = initial_message or make_user_message("initial")
        self.start_calls: list[TaskDefinition] = []
        self.response_calls: list[tuple[ConversationMessage, ...]] = []

    def start(self, task: TaskDefinition) -> ConversationMessage:
        """Record task and return or raise."""
        self.start_calls.append(task)
        if self.stage == "start":
            raise self.error
        return self.initial_message

    def respond(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> ConversationMessage | None:
        """Record messages and raise at the response stage."""
        self.response_calls.append(messages)
        if self.stage == "respond":
            raise self.error
        return None


def make_task(
    task_id: str = "task-1",
    environment: EnvironmentName = EnvironmentName.AIRLINE,
) -> TaskDefinition:
    """Build one task definition."""
    return TaskDefinition(
        task_id=task_id,
        environment=environment,
        instruction="SENSITIVE TASK INSTRUCTION",
    )


def make_config(
    *,
    task_id: str = "task-1",
    environment: EnvironmentName = EnvironmentName.AIRLINE,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    max_steps: int = 5,
    seed: int = 7,
    concurrency: int = 1,
) -> ExperimentConfig:
    """Build one valid experiment configuration."""
    return ExperimentConfig(
        experiment_id="experiment-1",
        variant=variant,
        environment=environment,
        task_ids=[task_id],
        max_steps=max_steps,
        seed=seed,
        concurrency=concurrency,
    )


def make_tool(
    name: str = "lookup",
    *,
    description: str | None = "SENSITIVE TOOL DESCRIPTION",
    parameter_name: str = "query",
    parameter_description: str | None = "Query description.",
) -> ToolDefinition:
    """Build one declarative tool definition."""
    return ToolDefinition(
        name=name,
        description=description,
        parameters=[
            ToolParameter(
                name=parameter_name,
                type="string",
                description=parameter_description,
                required=True,
            )
        ],
    )


def make_bundle(
    *,
    tools: tuple[ToolDefinition, ...] | None = None,
) -> PromptBundle:
    """Build prompt materials with distinguishable content."""
    return PromptBundle(
        system_prompt="System <exact> & unchanged.",
        wiki_rules=(
            "Rule <one> & exact.",
            "Second  rule with  spaces.",
            "Third rule.",
        ),
        tools=tools if tools is not None else (make_tool(),),
    )


def make_user_message(content: str = "Initial user message.") -> ConversationMessage:
    """Build one user-role message."""
    return ConversationMessage(role=MessageRole.USER, content=content)


def make_response(
    response_id: str,
    message: ConversationMessage | None = None,
) -> ModelResponse:
    """Build one provider-neutral response."""
    if message is None:
        message = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=f"Final {response_id}.",
        )
    return ModelResponse(
        response_id=response_id,
        model="deepseek-v4-flash",
        message=message,
        finish_reason="stop",
    )


def make_session(
    task: TaskDefinition,
    bundle: PromptBundle,
    executor: FakeToolExecutor | LocalToolExecutor | None = None,
) -> EnvironmentSession:
    """Build an environment session aligned with task and prompt tools."""
    return EnvironmentSession(
        task=task,
        tools=bundle.tools,
        tool_executor=executor or FakeToolExecutor([]),
    )


def make_runner(
    model_client: ModelClient,
    provider: EnvironmentProvider,
    simulator: UserSimulator,
) -> SingleTaskExperimentRunner:
    """Build the production runner from injected offline dependencies."""
    return SingleTaskExperimentRunner(
        model_client=model_client,
        environment_provider=provider,
        user_simulator=simulator,
    )


def make_direct_loop_result(
    response_id: str = "response-1",
) -> AgentLoopResult:
    """Build one direct final-response loop result."""
    initial = make_user_message()
    response = make_response(response_id)
    assistant = response.message
    step = AgentStepResult(
        model_response=response,
        tool_records=(),
        appended_messages=(assistant,),
        next_messages=(initial, assistant),
    )
    trajectory_step = TrajectoryStep(
        step_index=0,
        messages=[assistant],
        tool_calls=[],
    )
    return AgentLoopResult(
        steps=(step,),
        trajectory=(trajectory_step,),
        final_messages=step.next_messages,
        termination_reason=AgentTerminationReason.FINAL_RESPONSE,
    )


def make_direct_experiment_result(
    reason: SingleTaskTerminationReason = SingleTaskTerminationReason.USER_DONE,
) -> SingleTaskExperimentResult:
    """Build one direct experiment result for dataclass contract tests."""
    task = make_task()
    bundle = make_bundle()
    loop_result = make_direct_loop_result()
    return SingleTaskExperimentResult(
        experiment_id="experiment-1",
        task=task,
        variant=ExperimentVariant.BASELINE,
        applied_prompt=bundle,
        agent_runs=(loop_result,),
        trajectory=loop_result.trajectory,
        final_messages=loop_result.final_messages,
        termination_reason=reason,
    )


def test_single_task_termination_reason_values_are_exact() -> None:
    assert [reason.value for reason in SingleTaskTerminationReason] == [
        "user_done",
        "max_steps",
    ]


@pytest.mark.parametrize(
    ("reason", "expected_completed"),
    [
        (SingleTaskTerminationReason.USER_DONE, True),
        (SingleTaskTerminationReason.MAX_STEPS, False),
    ],
)
def test_experiment_result_contract_and_properties(
    reason: SingleTaskTerminationReason,
    expected_completed: bool,
) -> None:
    result = make_direct_experiment_result(reason)
    loop_result = result.agent_runs[0]

    assert not hasattr(result, "__dict__")
    assert set(SingleTaskExperimentResult.__slots__) == {
        "experiment_id",
        "task",
        "variant",
        "applied_prompt",
        "agent_runs",
        "trajectory",
        "final_messages",
        "termination_reason",
    }
    assert {field.name for field in fields(SingleTaskExperimentResult)} == {
        "experiment_id",
        "task",
        "variant",
        "applied_prompt",
        "agent_runs",
        "trajectory",
        "final_messages",
        "termination_reason",
    }
    assert result.completed is expected_completed
    assert result.step_count == 1
    assert result.final_model_response is loop_result.final_model_response
    assert result.experiment_id == "experiment-1"
    assert result.task is result.task
    assert result.applied_prompt is result.applied_prompt
    assert result.agent_runs[0] is loop_result
    assert not hasattr(result, "reward")
    assert not hasattr(result, "environment_session")
    assert not hasattr(result, "tool_executor")
    assert not hasattr(result, "model_client")
    assert not hasattr(result, "user_simulator")

    with pytest.raises(FrozenInstanceError):
        result.agent_runs = ()


@pytest.mark.parametrize("experiment_id", ["", " ", "\t\n"])
def test_experiment_result_rejects_blank_experiment_id(
    experiment_id: str,
) -> None:
    valid = make_direct_experiment_result()

    with pytest.raises(ValueError, match="experiment_id must not be blank"):
        SingleTaskExperimentResult(
            experiment_id=experiment_id,
            task=valid.task,
            variant=valid.variant,
            applied_prompt=valid.applied_prompt,
            agent_runs=valid.agent_runs,
            trajectory=valid.trajectory,
            final_messages=valid.final_messages,
            termination_reason=valid.termination_reason,
        )


def test_experiment_result_rejects_empty_runs() -> None:
    valid = make_direct_experiment_result()

    with pytest.raises(ValueError, match="agent_runs must not be empty"):
        SingleTaskExperimentResult(
            experiment_id=valid.experiment_id,
            task=valid.task,
            variant=valid.variant,
            applied_prompt=valid.applied_prompt,
            agent_runs=(),
            trajectory=valid.trajectory,
            final_messages=valid.final_messages,
            termination_reason=valid.termination_reason,
        )


def test_experiment_result_rejects_empty_or_mismatched_trajectory() -> None:
    valid = make_direct_experiment_result()

    with pytest.raises(ValueError, match="trajectory must not be empty"):
        SingleTaskExperimentResult(
            experiment_id=valid.experiment_id,
            task=valid.task,
            variant=valid.variant,
            applied_prompt=valid.applied_prompt,
            agent_runs=valid.agent_runs,
            trajectory=(),
            final_messages=valid.final_messages,
            termination_reason=valid.termination_reason,
        )

    with pytest.raises(
        ValueError,
        match="trajectory length must match total agent steps",
    ):
        SingleTaskExperimentResult(
            experiment_id=valid.experiment_id,
            task=valid.task,
            variant=valid.variant,
            applied_prompt=valid.applied_prompt,
            agent_runs=(valid.agent_runs[0], valid.agent_runs[0]),
            trajectory=valid.trajectory,
            final_messages=valid.final_messages,
            termination_reason=valid.termination_reason,
        )


def test_experiment_result_rejects_empty_final_messages() -> None:
    valid = make_direct_experiment_result()

    with pytest.raises(ValueError, match="final_messages must not be empty"):
        SingleTaskExperimentResult(
            experiment_id=valid.experiment_id,
            task=valid.task,
            variant=valid.variant,
            applied_prompt=valid.applied_prompt,
            agent_runs=valid.agent_runs,
            trajectory=valid.trajectory,
            final_messages=(),
            termination_reason=valid.termination_reason,
        )


def test_orchestration_error_extends_application_error() -> None:
    assert issubclass(
        ExperimentOrchestrationError,
        PromptEngineeringWorkbenchError,
    )


def test_runner_preserves_dependencies_without_calling_them() -> None:
    task = make_task()
    bundle = make_bundle()
    model_client = FakeModelClient([make_response("unused")])
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])

    runner = make_runner(model_client, provider, simulator)

    assert runner._model_client is model_client
    assert runner._environment_provider is provider
    assert runner._user_simulator is simulator
    assert model_client.requests == []
    assert provider.calls == []
    assert simulator.start_calls == []
    assert simulator.response_calls == []


def test_runner_construction_does_not_read_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"environment access is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", forbidden)

    SingleTaskExperimentRunner(
        FakeModelClient([]),
        FakeEnvironmentProvider([]),
        FakeUserSimulator([], []),
    )


@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        ("empty_tasks", TASK_ID_ERROR),
        ("multiple_tasks", TASK_ID_ERROR),
        ("wrong_task", TASK_ID_ERROR),
        ("environment", ENVIRONMENT_ERROR),
        ("concurrency", CONCURRENCY_ERROR),
    ],
)
def test_invalid_config_is_rejected_before_dependencies_or_ablation(
    case: str,
    expected_error: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    config = make_config()
    if case == "empty_tasks":
        config.task_ids.clear()
    elif case == "multiple_tasks":
        config.task_ids.append("task-2")
    elif case == "wrong_task":
        config.task_ids[0] = "other-task"
    elif case == "environment":
        config.environment = EnvironmentName.RETAIL
    else:
        config.concurrency = 2

    def forbidden_ablation(*args: object, **kwargs: object) -> PromptBundle:
        raise AssertionError(f"ablation must not run: {args}, {kwargs}")

    monkeypatch.setattr(runner_module, "apply_ablation", forbidden_ablation)
    model_client = FakeModelClient([])
    provider = FakeEnvironmentProvider([])
    simulator = FakeUserSimulator([], [])

    with pytest.raises(ExperimentOrchestrationError) as captured:
        make_runner(model_client, provider, simulator).run(
            config,
            task,
            make_bundle(),
        )

    assert str(captured.value) == expected_error
    assert task.instruction not in str(captured.value)
    assert provider.calls == []
    assert simulator.start_calls == []
    assert simulator.response_calls == []
    assert model_client.requests == []


def test_provider_receives_original_task_once() -> None:
    task = make_task()
    bundle = make_bundle()
    session = make_session(task, bundle)
    provider = FakeEnvironmentProvider([session])
    model_client = FakeModelClient([make_response("response-1")])
    simulator = FakeUserSimulator([make_user_message()], [None])

    result = make_runner(model_client, provider, simulator).run(
        make_config(),
        task,
        bundle,
    )

    assert result.completed is True
    assert provider.calls == [task]
    assert provider.calls[0] is task
    assert provider.remaining_session_count == 0


def test_provider_session_requires_identical_task_object() -> None:
    task = make_task()
    equal_but_distinct_task = make_task()
    assert equal_but_distinct_task == task
    assert equal_but_distinct_task is not task
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(equal_but_distinct_task, bundle)])
    model_client = FakeModelClient([])
    simulator = FakeUserSimulator([], [])

    with pytest.raises(ExperimentOrchestrationError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert str(captured.value) == SESSION_TASK_ERROR
    assert provider.calls == [task]
    assert simulator.start_calls == []
    assert model_client.requests == []


def mismatched_tools(
    case: str,
    original: tuple[ToolDefinition, ...],
) -> tuple[ToolDefinition, ...]:
    """Build one tool tuple that differs in a specific contract dimension."""
    first, second = original
    if case == "count":
        return (first,)
    if case == "order":
        return (second, first)
    if case == "name":
        return (make_tool("different"), second)
    if case == "description":
        return (make_tool(first.name, description="changed"), second)
    return (
        make_tool(
            first.name,
            parameter_name="different_parameter",
        ),
        second,
    )


@pytest.mark.parametrize(
    "case",
    ["count", "order", "name", "description", "parameter"],
)
def test_environment_tools_must_match_original_prompt_exactly(case: str) -> None:
    task = make_task()
    original_tools = (make_tool("first"), make_tool("second"))
    bundle = make_bundle(tools=original_tools)
    wrong_tools = mismatched_tools(case, original_tools)
    executor = FakeToolExecutor([()])
    session = EnvironmentSession(
        task=task,
        tools=wrong_tools,
        tool_executor=executor,
    )
    session_before = tuple(tool.model_dump() for tool in session.tools)
    bundle_before = bundle.model_dump()
    provider = FakeEnvironmentProvider([session])
    simulator = FakeUserSimulator([], [])
    model_client = FakeModelClient([])

    with pytest.raises(ExperimentOrchestrationError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert str(captured.value) == TOOLS_ERROR
    assert "SENSITIVE TOOL DESCRIPTION" not in str(captured.value)
    assert tuple(tool.model_dump() for tool in session.tools) == session_before
    assert bundle.model_dump() == bundle_before
    assert executor.calls == []
    assert simulator.start_calls == []
    assert model_client.requests == []


def test_apply_ablation_is_called_once_with_variant_and_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    bundle = make_bundle()
    config = make_config(
        variant=ExperimentVariant.WIKI_RANDOM,
        seed=123,
    )
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([make_response("response-1")])
    calls: list[tuple[PromptBundle, ExperimentVariant, int]] = []
    original_apply = apply_ablation

    def recording_apply(
        received_bundle: PromptBundle,
        variant: ExperimentVariant,
        *,
        seed: int,
    ) -> PromptBundle:
        calls.append((received_bundle, variant, seed))
        return original_apply(received_bundle, variant, seed=seed)

    monkeypatch.setattr(runner_module, "apply_ablation", recording_apply)

    result = make_runner(model_client, provider, simulator).run(
        config,
        task,
        bundle,
    )

    assert calls == [(bundle, ExperimentVariant.WIKI_RANDOM, 123)]
    assert calls[0][0] is bundle
    assert result.applied_prompt is not bundle


@pytest.mark.parametrize("variant", list(ExperimentVariant))
def test_all_ablation_variants_run_without_modifying_original(
    variant: ExperimentVariant,
) -> None:
    task = make_task()
    bundle = make_bundle()
    before = bundle.model_dump()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([make_response("response-1")])

    result = make_runner(model_client, provider, simulator).run(
        make_config(variant=variant),
        task,
        bundle,
    )

    assert result.variant is variant
    assert result.applied_prompt is not bundle
    assert bundle.model_dump() == before
    assert result.applied_prompt == apply_ablation(bundle, variant, seed=7)


def test_no_tool_description_compares_before_ablation_and_reaches_model() -> None:
    task = make_task()
    bundle = make_bundle()
    original_tool = bundle.tools[0]
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([make_response("response-1")])

    result = make_runner(model_client, provider, simulator).run(
        make_config(variant=ExperimentVariant.NO_TOOL_DESC),
        task,
        bundle,
    )

    assert original_tool.description == "SENSITIVE TOOL DESCRIPTION"
    assert result.applied_prompt.tools[0].description is None
    assert result.applied_prompt.tools[0].parameters[0].description is None
    assert model_client.requests[0].tools[0] is result.applied_prompt.tools[0]
    assert model_client.requests[0].tools[0] is not original_tool


def test_system_message_uses_fixed_structure_and_applied_wiki_order() -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    initial_user = make_user_message("Keep this exact user message.")
    simulator = FakeUserSimulator([initial_user], [None])
    model_client = FakeModelClient([make_response("response-1")])

    result = make_runner(model_client, provider, simulator).run(
        make_config(variant=ExperimentVariant.WIKI_RANDOM, seed=3),
        task,
        bundle,
    )

    request = model_client.requests[0]
    system_message = request.messages[0]
    content = system_message.content
    assert content is not None
    assert system_message.role is MessageRole.SYSTEM
    assert system_message.tool_call_id is None
    assert system_message.reasoning_content is None
    assert system_message.tool_calls == []
    assert content.startswith("<system_prompt>\n")
    assert content.endswith("\n</wiki_rules>")
    assert content.count(result.applied_prompt.system_prompt) == 1
    assert content.count("<wiki_rules>") == 1
    assert content.count("</wiki_rules>") == 1
    positions = [content.index(rule) for rule in result.applied_prompt.wiki_rules]
    assert positions == sorted(positions)
    for index, rule in enumerate(result.applied_prompt.wiki_rules, start=1):
        assert content.count(rule) == 1
        assert f'<rule index="{index}">\n{rule}\n</rule>' in content
    assert "lookup" not in content
    assert "SENSITIVE TOOL DESCRIPTION" not in content
    assert request.messages == [system_message, initial_user]
    assert request.messages[1] is initial_user


@pytest.mark.parametrize(
    "invalid_message",
    [
        ConversationMessage(role=MessageRole.SYSTEM, content="invalid"),
        ConversationMessage(role=MessageRole.ASSISTANT, content="invalid"),
        ConversationMessage(
            role=MessageRole.TOOL,
            content="invalid",
            tool_call_id="call-1",
        ),
    ],
)
def test_start_requires_user_role_without_repair(
    invalid_message: ConversationMessage,
) -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([invalid_message], [])
    model_client = FakeModelClient([])
    before = invalid_message.model_dump()

    with pytest.raises(ExperimentOrchestrationError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert str(captured.value) == USER_MESSAGE_ERROR
    assert simulator.start_calls == [task]
    assert simulator.start_calls[0] is task
    assert simulator.response_calls == []
    assert invalid_message.model_dump() == before
    assert model_client.requests == []


def test_single_final_response_builds_initial_request_and_user_done_result() -> None:
    task = make_task()
    bundle = make_bundle()
    initial_user = make_user_message("Original initial user.")
    final_response = make_response("response-1")
    model_client = FakeModelClient([final_response])
    executor = FakeToolExecutor([])
    session = make_session(task, bundle, executor)
    provider = FakeEnvironmentProvider([session])
    simulator = FakeUserSimulator([initial_user], [None])

    result = make_runner(model_client, provider, simulator).run(
        make_config(),
        task,
        bundle,
    )

    assert len(model_client.requests) == 1
    request = model_client.requests[0]
    assert [message.role for message in request.messages] == [
        MessageRole.SYSTEM,
        MessageRole.USER,
    ]
    assert request.messages[1] is initial_user
    assert request.tools == list(result.applied_prompt.tools)
    assert all(
        actual is expected
        for actual, expected in zip(
            request.tools,
            result.applied_prompt.tools,
            strict=True,
        )
    )
    assert request.thinking.value == "enabled"
    assert request.reasoning_effort is None
    assert request.tool_choice.value == "auto"
    assert request.max_tokens is None
    assert executor.calls == []
    assert simulator.start_calls == [task]
    assert len(simulator.response_calls) == 1
    assert simulator.response_calls[0] is result.agent_runs[0].final_messages
    assert result.termination_reason is SingleTaskTerminationReason.USER_DONE
    assert result.completed is True
    assert result.step_count == 1
    assert len(result.agent_runs) == 1
    assert len(result.trajectory) == 1
    assert result.final_messages is result.agent_runs[0].final_messages
    assert result.final_model_response is final_response


def test_complete_offline_tool_chain_uses_environment_executor() -> None:
    task = make_task()
    bundle = make_bundle()
    received_arguments: list[dict[str, object]] = []

    def lookup(arguments: dict[str, object]) -> object:
        received_arguments.append(arguments)
        return {"answer": arguments["query"]}

    executor = LocalToolExecutor({"lookup": lookup})
    session = make_session(task, bundle, executor)
    provider = FakeEnvironmentProvider([session])
    initial_user = make_user_message("Look this up.")
    simulator = FakeUserSimulator([initial_user], [None])
    call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json='{"query":"offline"}',
    )
    tool_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content="Need the environment tool.",
        tool_calls=[call],
    )
    final_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="The lookup is complete.",
    )
    first_response = make_response("response-1", tool_assistant)
    final_response = make_response("response-2", final_assistant)
    model_client = FakeModelClient([first_response, final_response])

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=4),
        task,
        bundle,
    )

    assert received_arguments == [{"query": "offline"}]
    assert len(model_client.requests) == 2
    assert result.completed is True
    assert result.step_count == 2
    assert len(result.agent_runs) == 1
    assert len(result.trajectory) == 2
    first_step = result.agent_runs[0].steps[0]
    assert first_step.model_response is first_response
    assert first_step.model_response.message is tool_assistant
    assert first_step.tool_records[0].result == '{"answer":"offline"}'
    tool_message = first_step.appended_messages[1]
    assert tool_message.role is MessageRole.TOOL
    assert tool_message.content == '{"answer":"offline"}'
    assert model_client.requests[1].messages[-2] is tool_assistant
    assert model_client.requests[1].messages[-1] is tool_message
    assert result.final_model_response is final_response
    assert simulator.response_calls[0] is result.agent_runs[0].final_messages


def test_user_follow_up_starts_new_agent_run_without_reopening_boundaries() -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    initial_user = make_user_message("Initial.")
    follow_up = make_user_message("Please continue.")
    simulator = FakeUserSimulator([initial_user], [follow_up, None])
    first_response = make_response("response-1")
    second_response = make_response("response-2")
    model_client = FakeModelClient([first_response, second_response])

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=3),
        task,
        bundle,
    )

    assert len(provider.calls) == 1
    assert provider.calls[0] is task
    assert len(simulator.start_calls) == 1
    assert simulator.start_calls[0] is task
    assert len(simulator.response_calls) == 2
    assert len(model_client.requests) == 2
    first_request, second_request = model_client.requests
    assert second_request is not first_request
    assert second_request.messages == [
        *result.agent_runs[0].final_messages,
        follow_up,
    ]
    assert all(
        actual is expected
        for actual, expected in zip(
            second_request.messages[:-1],
            result.agent_runs[0].final_messages,
            strict=True,
        )
    )
    assert second_request.messages[-1] is follow_up
    assert second_request.messages[0] is first_request.messages[0]
    assert second_request.tools == first_request.tools
    assert second_request.tools[0] is first_request.tools[0]
    assert len(result.agent_runs) == 2
    assert result.agent_runs[0].final_model_response is first_response
    assert result.agent_runs[1].final_model_response is second_response
    assert result.completed is True
    assert result.step_count == 2
    assert [step.step_index for step in result.trajectory] == [0, 1]
    assert result.final_messages is result.agent_runs[1].final_messages


@pytest.mark.parametrize(
    "invalid_response",
    [
        ConversationMessage(role=MessageRole.SYSTEM, content="invalid"),
        ConversationMessage(role=MessageRole.ASSISTANT, content="invalid"),
        ConversationMessage(
            role=MessageRole.TOOL,
            content="invalid",
            tool_call_id="call-1",
        ),
    ],
)
def test_respond_requires_user_role_and_stops_before_another_model_call(
    invalid_response: ConversationMessage,
) -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator(
        [make_user_message()],
        [invalid_response],
    )
    model_client = FakeModelClient(
        [make_response("response-1"), make_response("unused")]
    )
    before = invalid_response.model_dump()

    with pytest.raises(ExperimentOrchestrationError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(max_steps=3),
            task,
            bundle,
        )

    assert str(captured.value) == USER_MESSAGE_ERROR
    assert invalid_response.model_dump() == before
    assert len(model_client.requests) == 1
    assert len(simulator.response_calls) == 1


def test_agent_loop_max_steps_stops_without_asking_user() -> None:
    task = make_task()
    bundle = make_bundle()
    call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json="{}",
    )
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=[call],
    )
    response = make_response("response-1", assistant)
    record = ToolCallRecord(
        call_id="call-1",
        tool_name="lookup",
        arguments={},
        result="tool result",
    )
    executor = FakeToolExecutor([(record,)])
    provider = FakeEnvironmentProvider([make_session(task, bundle, executor)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([response, make_response("unused")])

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=1),
        task,
        bundle,
    )

    assert len(model_client.requests) == 1
    assert len(executor.calls) == 1
    assert simulator.response_calls == []
    assert simulator.remaining_response_count == 1
    assert result.termination_reason is SingleTaskTerminationReason.MAX_STEPS
    assert result.completed is False
    assert result.step_count == 1
    assert len(result.agent_runs) == 1
    assert result.agent_runs[0].termination_reason is (AgentTerminationReason.MAX_STEPS)
    assert result.final_messages is result.agent_runs[0].final_messages


def test_user_follow_up_at_exhausted_budget_is_preserved_without_model_call() -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    follow_up = make_user_message("One more question.")
    simulator = FakeUserSimulator([make_user_message()], [follow_up])
    first_response = make_response("response-1")
    model_client = FakeModelClient([first_response, make_response("unused")])

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=1),
        task,
        bundle,
    )

    assert len(model_client.requests) == 1
    assert len(simulator.response_calls) == 1
    assert result.termination_reason is SingleTaskTerminationReason.MAX_STEPS
    assert result.completed is False
    assert result.step_count == 1
    assert len(result.agent_runs) == 1
    assert result.final_messages == (
        *result.agent_runs[0].final_messages,
        follow_up,
    )
    assert result.final_messages[-1] is follow_up
    assert len(result.trajectory) == 1


def test_multiple_user_turns_share_one_total_step_budget() -> None:
    task = make_task()
    bundle = make_bundle()
    first_response = make_response("response-1")
    call = ModelToolCall(
        call_id="call-2",
        tool_name="lookup",
        arguments_json="{}",
    )
    second_response = make_response(
        "response-2",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[call],
        ),
    )
    record = ToolCallRecord(
        call_id="call-2",
        tool_name="lookup",
        arguments={},
        result="second tool result",
    )
    executor = FakeToolExecutor([(record,)])
    provider = FakeEnvironmentProvider([make_session(task, bundle, executor)])
    follow_up = make_user_message("Continue once.")
    simulator = FakeUserSimulator(
        [make_user_message()],
        [follow_up, None],
    )
    model_client = FakeModelClient(
        [first_response, second_response, make_response("unused")]
    )

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=2),
        task,
        bundle,
    )

    assert len(model_client.requests) == 2
    assert len(executor.calls) == 1
    assert len(result.agent_runs) == 2
    assert result.agent_runs[0].step_count == 1
    assert result.agent_runs[1].step_count == 1
    assert result.agent_runs[1].termination_reason is (AgentTerminationReason.MAX_STEPS)
    assert result.step_count == 2
    assert result.completed is False
    assert result.termination_reason is SingleTaskTerminationReason.MAX_STEPS
    assert len(simulator.response_calls) == 1
    assert simulator.remaining_response_count == 1


def test_global_trajectory_reindexes_runs_and_preserves_elements() -> None:
    task = make_task()
    bundle = make_bundle()
    first_response = make_response("response-1")
    call = ModelToolCall(
        call_id="call-2",
        tool_name="lookup",
        arguments_json="{}",
    )
    second_tool_response = make_response(
        "response-2",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            reasoning_content="Need a tool.",
            tool_calls=[call],
        ),
    )
    third_response = make_response("response-3")
    record = ToolCallRecord(
        call_id="call-2",
        tool_name="lookup",
        arguments={},
        result="tool result",
    )
    records = (record,)
    executor = FakeToolExecutor([records])
    provider = FakeEnvironmentProvider([make_session(task, bundle, executor)])
    simulator = FakeUserSimulator(
        [make_user_message()],
        [make_user_message("Continue."), None],
    )
    model_client = FakeModelClient(
        [first_response, second_tool_response, third_response]
    )

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=4),
        task,
        bundle,
    )

    assert len(result.agent_runs) == 2
    assert [step.step_index for step in result.agent_runs[0].trajectory] == [0]
    assert [step.step_index for step in result.agent_runs[1].trajectory] == [0, 1]
    assert [step.step_index for step in result.trajectory] == [0, 1, 2]
    assert len(result.trajectory) == sum(run.step_count for run in result.agent_runs)
    original_steps = (
        *result.agent_runs[0].trajectory,
        *result.agent_runs[1].trajectory,
    )
    for global_step, original_step in zip(
        result.trajectory,
        original_steps,
        strict=True,
    ):
        assert global_step is not original_step
        assert len(global_step.messages) == len(original_step.messages)
        assert len(global_step.tool_calls) == len(original_step.tool_calls)
        assert all(
            actual is expected
            for actual, expected in zip(
                global_step.messages,
                original_step.messages,
                strict=True,
            )
        )
        assert all(
            actual is expected
            for actual, expected in zip(
                global_step.tool_calls,
                original_step.tool_calls,
                strict=True,
            )
        )
    assert result.trajectory[1].tool_calls[0] is record
    assert result.agent_runs[1].steps[0].tool_records is records
    assert all(
        len(step.messages) == len(run_step.messages)
        for step, run_step in zip(result.trajectory, original_steps, strict=True)
    )


def test_tool_error_record_continues_until_final_response() -> None:
    task = make_task()
    bundle = make_bundle()
    call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json='{"secret":"hidden"}',
    )
    first_response = make_response(
        "response-1",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[call],
        ),
    )
    final_response = make_response("response-2")
    error_record = ToolCallRecord(
        call_id="call-1",
        tool_name="lookup",
        arguments={"secret": "hidden"},
        error="Tool execution failed: ValueError.",
    )
    executor = FakeToolExecutor([(error_record,)])
    provider = FakeEnvironmentProvider([make_session(task, bundle, executor)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([first_response, final_response])

    result = make_runner(model_client, provider, simulator).run(
        make_config(max_steps=3),
        task,
        bundle,
    )

    assert result.completed is True
    assert result.step_count == 2
    assert len(model_client.requests) == 2
    assert model_client.requests[1].messages[-1].content == error_record.error
    assert result.trajectory[0].tool_calls[0] is error_record
    assert simulator.response_calls[0] is result.agent_runs[0].final_messages


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("provider failure"),
        KeyboardInterrupt("stop"),
        SystemExit("stop"),
    ],
)
def test_environment_provider_exceptions_propagate_unchanged(
    error: BaseException,
) -> None:
    task = make_task()
    provider = RaisingEnvironmentProvider(error)
    simulator = FakeUserSimulator([], [])
    model_client = FakeModelClient([])

    with pytest.raises(type(error)) as captured:
        make_runner(
            model_client,
            cast(EnvironmentProvider, provider),
            simulator,
        ).run(make_config(), task, make_bundle())

    assert captured.value is error
    assert provider.calls == [task]
    assert simulator.start_calls == []
    assert model_client.requests == []


@pytest.mark.parametrize("stage", ["start", "respond"])
def test_user_simulator_exceptions_propagate_unchanged(stage: str) -> None:
    task = make_task()
    bundle = make_bundle()
    error = RuntimeError(f"{stage} failure")
    simulator = RaisingUserSimulator(error, stage=stage)
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    model_client = FakeModelClient(
        [make_response("response-1")] if stage == "respond" else []
    )

    with pytest.raises(RuntimeError) as captured:
        make_runner(
            model_client,
            provider,
            cast(UserSimulator, simulator),
        ).run(make_config(), task, bundle)

    assert captured.value is error
    assert len(provider.calls) == 1
    assert len(simulator.start_calls) == 1
    if stage == "start":
        assert model_client.requests == []
        assert simulator.response_calls == []
    else:
        assert len(model_client.requests) == 1
        assert len(simulator.response_calls) == 1


def test_experiment_validation_error_propagates_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    bundle = make_bundle()
    error = ExperimentValidationError("ablation failure")

    def fail_ablation(*args: object, **kwargs: object) -> PromptBundle:
        raise error

    monkeypatch.setattr(runner_module, "apply_ablation", fail_ablation)
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([], [])
    model_client = FakeModelClient([])

    with pytest.raises(ExperimentValidationError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert captured.value is error
    assert len(provider.calls) == 1
    assert simulator.start_calls == []
    assert model_client.requests == []


def test_model_client_error_propagates_without_retry() -> None:
    task = make_task()
    bundle = make_bundle()
    error = ModelClientError("model failure")
    model_client = FakeModelClient([make_response("unused")], error=error)
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])

    with pytest.raises(ModelClientError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert captured.value is error
    assert len(model_client.requests) == 1
    assert simulator.response_calls == []


def test_tool_executor_error_propagates_without_retry() -> None:
    task = make_task()
    bundle = make_bundle()
    call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json="{}",
    )
    response = make_response(
        "response-1",
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call]),
    )
    error = ToolExecutorError("tool failure")
    executor = FakeToolExecutor([()], error=error)
    provider = FakeEnvironmentProvider([make_session(task, bundle, executor)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([response])

    with pytest.raises(ToolExecutorError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert captured.value is error
    assert len(model_client.requests) == 1
    assert len(executor.calls) == 1
    assert simulator.response_calls == []


def test_agent_step_error_propagates_without_retry() -> None:
    task = make_task()
    bundle = make_bundle()
    call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json="{}",
    )
    response = make_response(
        "response-1",
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call]),
    )
    mismatched = ToolCallRecord(
        call_id="wrong",
        tool_name="lookup",
        arguments={},
        result="wrong",
    )
    executor = FakeToolExecutor([(mismatched,)])
    provider = FakeEnvironmentProvider([make_session(task, bundle, executor)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([response])

    with pytest.raises(AgentStepError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert str(captured.value) == (
        "Tool executor returned records that do not match the requested tool calls."
    )
    assert len(model_client.requests) == 1
    assert len(executor.calls) == 1


class RaisingAgentLoopRunner:
    """Agent loop test double that raises one configured error."""

    def __init__(self, error: AgentLoopError) -> None:
        self.error = error
        self.calls: list[tuple[ModelRequest, int]] = []

    def run(
        self,
        request: ModelRequest,
        *,
        max_steps: int,
    ) -> AgentLoopResult:
        """Record the request and raise."""
        self.calls.append((request, max_steps))
        raise self.error


def test_agent_loop_error_propagates_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    bundle = make_bundle()
    error = AgentLoopError("loop failure")
    raising_loop = RaisingAgentLoopRunner(error)
    monkeypatch.setattr(
        runner_module,
        "AgentLoopRunner",
        lambda step_runner: raising_loop,
    )
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([])

    with pytest.raises(AgentLoopError) as captured:
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert captured.value is error
    assert len(raising_loop.calls) == 1
    assert simulator.response_calls == []
    assert model_client.requests == []


def test_fake_assertion_error_propagates_without_retry() -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([])

    with pytest.raises(AssertionError, match="no responses remaining"):
        make_runner(model_client, provider, simulator).run(
            make_config(),
            task,
            bundle,
        )

    assert len(model_client.requests) == 1
    assert simulator.response_calls == []


def test_runner_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([make_response("response-1")])
    runner = make_runner(model_client, provider, simulator)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    result = runner.run(make_config(), task, bundle)

    assert result.completed is True


def test_runner_does_not_modify_global_random_state() -> None:
    task = make_task()
    bundle = make_bundle()
    provider = FakeEnvironmentProvider([make_session(task, bundle)])
    simulator = FakeUserSimulator([make_user_message()], [None])
    model_client = FakeModelClient([make_response("response-1")])
    state_before = random.getstate()

    make_runner(model_client, provider, simulator).run(
        make_config(variant=ExperimentVariant.WIKI_RANDOM, seed=99),
        task,
        bundle,
    )

    assert random.getstate() == state_before
