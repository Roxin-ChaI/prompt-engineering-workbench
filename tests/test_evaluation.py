"""Offline tests for task evaluation and final result assembly."""

import builtins
import os
import random
import socket
from typing import cast

import pytest

import prompt_engineering_workbench.evaluation as evaluation_module
from prompt_engineering_workbench.agent_loop import (
    AgentLoopResult,
    AgentTerminationReason,
)
from prompt_engineering_workbench.agent_step import AgentStepResult
from prompt_engineering_workbench.environment import EnvironmentSession
from prompt_engineering_workbench.evaluation import (
    DeterministicTaskEvaluator,
    EvaluatedExperimentRunner,
    TaskEvaluator,
)
from prompt_engineering_workbench.exceptions import (
    AgentLoopError,
    AgentStepError,
    EvaluationContractError,
    ExperimentOrchestrationError,
    ExperimentValidationError,
    ModelClientError,
    TaskEvaluatorError,
    ToolExecutorError,
)
from prompt_engineering_workbench.experiment_runner import (
    SingleTaskExperimentResult,
    SingleTaskExperimentRunner,
    SingleTaskTerminationReason,
)
from prompt_engineering_workbench.models import (
    ConversationMessage,
    EnvironmentName,
    ExperimentConfig,
    ExperimentResult,
    ExperimentVariant,
    MessageRole,
    ModelResponse,
    ModelToolCall,
    PromptBundle,
    TaskDefinition,
    TaskEvaluation,
    TaskSuccessCriteria,
    ToolCallRecord,
    ToolDefinition,
    ToolParameter,
    TrajectoryStep,
)
from prompt_engineering_workbench.tool_executor import LocalToolExecutor
from tests.fakes.fake_environment import FakeEnvironmentProvider
from tests.fakes.fake_model_client import FakeModelClient
from tests.fakes.fake_task_evaluator import FakeTaskEvaluator
from tests.fakes.fake_user_simulator import FakeUserSimulator

EXECUTION_ERROR = (
    "Single-task execution result does not match the requested experiment."
)
EVALUATOR_ERROR = "Task evaluator must return a TaskEvaluation."
METADATA_ERROR = "Evaluation metadata could not be copied safely."
RESULT_ERROR = "Final experiment result could not be constructed safely."


def make_task() -> TaskDefinition:
    """Build a task with distinguishable sensitive content."""
    return TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.AIRLINE,
        instruction="SENSITIVE TASK INSTRUCTION",
    )


def make_task_with_criteria(
    criteria: TaskSuccessCriteria | None = None,
) -> TaskDefinition:
    """Build a task carrying an explicit deterministic evaluation contract."""
    return TaskDefinition(
        task_id="task-criteria",
        environment=EnvironmentName.AIRLINE,
        instruction="Complete the evaluated task.",
        success_criteria=criteria or TaskSuccessCriteria(),
    )


def make_evaluation_evidence(
    *,
    response: str | None = "Final response.",
    tool_records: tuple[ToolCallRecord, ...] = (),
) -> tuple[tuple[ConversationMessage, ...], tuple[TrajectoryStep, ...]]:
    """Build normalized final messages and trajectory evidence."""
    user_message = ConversationMessage(
        role=MessageRole.USER,
        content="Complete the task.",
    )
    if response is None:
        messages = (user_message,)
        step_messages = [user_message]
    else:
        assistant_message = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=response,
        )
        messages = (user_message, assistant_message)
        step_messages = [assistant_message]
    trajectory = (
        TrajectoryStep(
            step_index=0,
            messages=step_messages,
            tool_calls=list(tool_records),
        ),
    )
    return messages, trajectory


def make_config(
    *,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    max_steps: int = 4,
) -> ExperimentConfig:
    """Build a valid single-task configuration."""
    return ExperimentConfig(
        experiment_id="experiment-1",
        variant=variant,
        environment=EnvironmentName.AIRLINE,
        task_ids=["task-1"],
        max_steps=max_steps,
        seed=7,
        concurrency=1,
    )


def make_bundle() -> PromptBundle:
    """Build prompt materials for offline runner calls."""
    return PromptBundle(
        system_prompt="Be precise.",
        wiki_rules=("Use the lookup tool when needed.",),
        tools=(
            ToolDefinition(
                name="lookup",
                description="Lookup a value.",
                parameters=[
                    ToolParameter(
                        name="query",
                        type="string",
                        required=True,
                    )
                ],
            ),
        ),
    )


def make_response(
    response_id: str = "response-1",
    message: ConversationMessage | None = None,
) -> ModelResponse:
    """Build a provider-neutral model response."""
    return ModelResponse(
        response_id=response_id,
        model="deepseek-v4-flash",
        message=message
        or ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Final response.",
        ),
        finish_reason="stop",
    )


def make_execution(
    *,
    task: TaskDefinition | None = None,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    reason: SingleTaskTerminationReason = SingleTaskTerminationReason.USER_DONE,
) -> SingleTaskExperimentResult:
    """Build a valid in-memory single-task execution."""
    task = task or make_task()
    bundle = make_bundle()
    user_message = ConversationMessage(
        role=MessageRole.USER,
        content="SECRET USER MESSAGE",
    )
    response = make_response()
    step_result = AgentStepResult(
        model_response=response,
        tool_records=(),
        appended_messages=(response.message,),
        next_messages=(user_message, response.message),
    )
    trajectory_step = TrajectoryStep(
        step_index=0,
        messages=[response.message],
        tool_calls=[],
    )
    loop_result = AgentLoopResult(
        steps=(step_result,),
        trajectory=(trajectory_step,),
        final_messages=step_result.next_messages,
        termination_reason=AgentTerminationReason.FINAL_RESPONSE,
    )
    return SingleTaskExperimentResult(
        experiment_id="experiment-1",
        task=task,
        variant=variant,
        applied_prompt=bundle,
        agent_runs=(loop_result,),
        trajectory=(trajectory_step,),
        final_messages=loop_result.final_messages,
        termination_reason=reason,
    )


class StubExperimentRunner:
    """Return or raise one configured single-task runner outcome."""

    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[tuple[ExperimentConfig, TaskDefinition, PromptBundle]] = []

    def run(
        self,
        config: ExperimentConfig,
        task: TaskDefinition,
        prompt_bundle: PromptBundle,
    ) -> SingleTaskExperimentResult:
        """Record original inputs and return or raise."""
        self.calls.append((config, task, prompt_bundle))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return cast(SingleTaskExperimentResult, self.outcome)


class ConfigurableEvaluator:
    """Return or raise an arbitrary evaluator outcome for boundary tests."""

    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[
            tuple[
                TaskDefinition,
                tuple[ConversationMessage, ...],
                tuple[TrajectoryStep, ...],
            ]
        ] = []

    def evaluate(
        self,
        task: TaskDefinition,
        messages: tuple[ConversationMessage, ...],
        trajectory: tuple[TrajectoryStep, ...],
    ) -> TaskEvaluation:
        """Record original inputs and return or raise."""
        self.calls.append((task, messages, trajectory))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return cast(TaskEvaluation, self.outcome)


class ExecutionProxy:
    """Expose execution-shaped attributes with selected invalid overrides."""

    def __init__(
        self,
        execution: SingleTaskExperimentResult,
        **overrides: object,
    ) -> None:
        values: dict[str, object] = {
            "experiment_id": execution.experiment_id,
            "task": execution.task,
            "variant": execution.variant,
            "applied_prompt": execution.applied_prompt,
            "agent_runs": execution.agent_runs,
            "trajectory": execution.trajectory,
            "final_messages": execution.final_messages,
            "termination_reason": execution.termination_reason,
            "completed": execution.completed,
            "step_count": execution.step_count,
        }
        values.update(overrides)
        for name, value in values.items():
            setattr(self, name, value)


def run_with_stubs(
    execution: object,
    evaluation: object,
    *,
    config: ExperimentConfig | None = None,
    task: TaskDefinition | None = None,
    bundle: PromptBundle | None = None,
) -> tuple[
    ExperimentResult,
    StubExperimentRunner,
    ConfigurableEvaluator,
]:
    """Run the evaluated boundary with recording test doubles."""
    config = config or make_config()
    task = task or make_task()
    bundle = bundle or make_bundle()
    runner = StubExperimentRunner(execution)
    evaluator = ConfigurableEvaluator(evaluation)
    result = EvaluatedExperimentRunner(
        cast(SingleTaskExperimentRunner, runner),
        evaluator,
    ).run(config, task, bundle)
    return result, runner, evaluator


def test_task_evaluator_is_runtime_checkable() -> None:
    evaluator = FakeTaskEvaluator([TaskEvaluation(reward=1.0, completed=True)])

    assert isinstance(evaluator, TaskEvaluator)
    assert isinstance(ConfigurableEvaluator(object()), TaskEvaluator)
    assert not isinstance(object(), TaskEvaluator)
    assert not isinstance(type("NoEvaluator", (), {})(), TaskEvaluator)


def test_deterministic_evaluator_satisfies_public_protocol() -> None:
    assert isinstance(DeterministicTaskEvaluator(), TaskEvaluator)


def test_deterministic_evaluator_passes_all_explicit_constraints() -> None:
    criteria = TaskSuccessCriteria(
        exact_response="Python REST API complete",
        required_response_substrings=("REST API",),
        forbidden_response_substrings=("failed",),
        required_tool_names=("search_docs",),
        forbidden_tool_names=("delete_record",),
    )
    task = make_task_with_criteria(criteria)
    tool_record = ToolCallRecord(
        call_id="call-1",
        tool_name="search_docs",
        arguments={"query": "Python"},
        result="found",
    )
    messages, trajectory = make_evaluation_evidence(
        response="  python rest api COMPLETE  ",
        tool_records=(tool_record,),
    )

    evaluation = DeterministicTaskEvaluator().evaluate(
        task,
        messages,
        trajectory,
    )

    assert evaluation.reward == 1.0
    assert evaluation.completed is True
    assert evaluation.metadata == {
        "evaluation_type": "deterministic_constraint_satisfaction",
        "criteria_total": 6,
        "criteria_passed": 6,
        "criteria_failed": 0,
    }


@pytest.mark.parametrize(
    "case",
    [
        "missing_final_response",
        "exact_response_mismatch",
        "required_substring_missing",
        "forbidden_substring_present",
        "required_tool_missing",
        "forbidden_tool_used",
    ],
)
def test_deterministic_evaluator_returns_binary_failure_for_unmet_constraints(
    case: str,
) -> None:
    criteria_values: dict[str, object] = {}
    response: str | None = "Final response."
    tool_records: tuple[ToolCallRecord, ...] = ()
    if case == "missing_final_response":
        response = None
    elif case == "exact_response_mismatch":
        criteria_values["exact_response"] = "Different response."
    elif case == "required_substring_missing":
        criteria_values["required_response_substrings"] = ("required text",)
    elif case == "forbidden_substring_present":
        criteria_values["forbidden_response_substrings"] = ("response",)
    elif case == "required_tool_missing":
        criteria_values["required_tool_names"] = ("search_docs",)
    else:
        criteria_values["forbidden_tool_names"] = ("delete_record",)
        tool_records = (
            ToolCallRecord(
                call_id="call-1",
                tool_name="delete_record",
                arguments={},
                result="deleted",
            ),
        )
    task = make_task_with_criteria(TaskSuccessCriteria(**criteria_values))
    messages, trajectory = make_evaluation_evidence(
        response=response,
        tool_records=tool_records,
    )

    evaluation = DeterministicTaskEvaluator().evaluate(
        task,
        messages,
        trajectory,
    )

    assert evaluation.reward == 0.0
    assert evaluation.completed is False
    assert evaluation.metadata["criteria_failed"] >= 1


def test_deterministic_evaluator_normalizes_response_text_only() -> None:
    criteria = TaskSuccessCriteria(
        exact_response="Python API",
        required_response_substrings=("PYTHON", "REST API"),
    )
    task = make_task_with_criteria(criteria)
    messages, trajectory = make_evaluation_evidence(
        response="  python api built a rest api  ",
    )

    evaluation = DeterministicTaskEvaluator().evaluate(task, messages, trajectory)

    assert evaluation.reward == 0.0
    assert evaluation.metadata == {
        "evaluation_type": "deterministic_constraint_satisfaction",
        "criteria_total": 4,
        "criteria_passed": 3,
        "criteria_failed": 1,
    }


def test_deterministic_evaluator_exact_response_uses_strip_and_casefold() -> None:
    task = make_task_with_criteria(
        TaskSuccessCriteria(exact_response="Python API"),
    )
    messages, trajectory = make_evaluation_evidence(response="  python api  ")

    evaluation = DeterministicTaskEvaluator().evaluate(task, messages, trajectory)

    assert evaluation.reward == 1.0
    assert evaluation.completed is True


def test_deterministic_evaluator_tool_names_are_strict() -> None:
    task = make_task_with_criteria(
        TaskSuccessCriteria(required_tool_names=("search_docs",)),
    )
    messages, trajectory = make_evaluation_evidence(
        tool_records=(
            ToolCallRecord(
                call_id="call-1",
                tool_name="Search_Docs",
                arguments={},
                result="found",
            ),
        ),
    )

    evaluation = DeterministicTaskEvaluator().evaluate(task, messages, trajectory)

    assert evaluation.reward == 0.0
    assert evaluation.completed is False


def test_required_tool_evaluation_counts_failed_execution_as_usage() -> None:
    task = make_task_with_criteria(
        TaskSuccessCriteria(required_tool_names=("search_docs",)),
    )
    messages, trajectory = make_evaluation_evidence(
        tool_records=(
            ToolCallRecord(
                call_id="call-1",
                tool_name="search_docs",
                arguments={},
                error="Tool execution failed: RuntimeError.",
            ),
        ),
    )

    evaluation = DeterministicTaskEvaluator().evaluate(task, messages, trajectory)

    assert evaluation.reward == 1.0
    assert evaluation.completed is True


def test_deterministic_evaluator_requires_explicit_success_criteria() -> None:
    task = make_task()
    messages, trajectory = make_evaluation_evidence()

    with pytest.raises(EvaluationContractError, match="explicit success criteria"):
        DeterministicTaskEvaluator().evaluate(task, messages, trajectory)


@pytest.mark.parametrize(
    ("messages", "trajectory"),
    [
        ((), make_evaluation_evidence()[1]),
        (list(make_evaluation_evidence()[0]), make_evaluation_evidence()[1]),
        (make_evaluation_evidence()[0], ()),
        (make_evaluation_evidence()[0], list(make_evaluation_evidence()[1])),
    ],
)
def test_deterministic_evaluator_rejects_malformed_evidence(
    messages: object,
    trajectory: object,
) -> None:
    task = make_task_with_criteria()

    with pytest.raises(EvaluationContractError, match="invalid evidence"):
        DeterministicTaskEvaluator().evaluate(
            task,
            cast(tuple[ConversationMessage, ...], messages),
            cast(tuple[TrajectoryStep, ...], trajectory),
        )


def test_deterministic_evaluator_maps_unexpected_internal_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task_with_criteria()
    messages, trajectory = make_evaluation_evidence()

    def fail_evaluation(*args: object) -> tuple[bool, ...]:
        raise RuntimeError("SENSITIVE INTERNAL DETAIL")

    monkeypatch.setattr(evaluation_module, "_evaluate_criteria", fail_evaluation)

    with pytest.raises(TaskEvaluatorError) as captured:
        DeterministicTaskEvaluator().evaluate(task, messages, trajectory)

    assert str(captured.value) == "Deterministic task evaluation failed."
    assert isinstance(captured.value.__cause__, RuntimeError)
    assert "SENSITIVE" not in str(captured.value)


def test_deterministic_evaluator_is_stateless_between_tasks() -> None:
    evaluator = DeterministicTaskEvaluator()
    passing_task = make_task_with_criteria(
        TaskSuccessCriteria(required_response_substrings=("final",)),
    )
    failing_task = make_task_with_criteria(
        TaskSuccessCriteria(required_response_substrings=("missing",)),
    )
    messages, trajectory = make_evaluation_evidence()

    passing = evaluator.evaluate(passing_task, messages, trajectory)
    failing = evaluator.evaluate(failing_task, messages, trajectory)

    assert passing.completed is True
    assert failing.completed is False


def test_evaluation_errors_extend_the_expected_taxonomy() -> None:
    assert issubclass(TaskEvaluatorError, Exception)
    assert issubclass(EvaluationContractError, TaskEvaluatorError)


def test_fake_task_evaluator_returns_in_order_and_preserves_identity() -> None:
    first = TaskEvaluation(reward=0.25, completed=False)
    second = TaskEvaluation(reward=1.5, completed=True)
    configured = [first, second]
    evaluator = FakeTaskEvaluator(configured)
    configured.clear()
    task = make_task()
    messages = make_execution(task=task).final_messages
    trajectory = make_execution(task=task).trajectory
    messages_before = tuple(messages)
    trajectory_before = tuple(trajectory)

    returned_first = evaluator.evaluate(task, messages, trajectory)
    returned_second = evaluator.evaluate(task, messages, trajectory)

    assert returned_first is first
    assert returned_second is second
    assert evaluator.calls[0][0] is task
    assert evaluator.calls[0][1] is messages
    assert evaluator.calls[0][2] is trajectory
    assert messages == messages_before
    assert trajectory == trajectory_before
    assert evaluator.remaining_evaluation_count == 0


def test_fake_task_evaluator_exhaustion_is_clear() -> None:
    evaluator = FakeTaskEvaluator([])
    execution = make_execution()

    with pytest.raises(
        AssertionError,
        match="FakeTaskEvaluator has no evaluations remaining",
    ):
        evaluator.evaluate(
            execution.task,
            execution.final_messages,
            execution.trajectory,
        )

    assert len(evaluator.calls) == 1


def test_fake_task_evaluator_propagates_configured_error() -> None:
    error = TaskEvaluatorError("evaluation unavailable")
    evaluator = FakeTaskEvaluator(
        [TaskEvaluation(reward=1.0, completed=True)],
        error=error,
    )
    execution = make_execution()

    with pytest.raises(TaskEvaluatorError) as captured:
        evaluator.evaluate(
            execution.task,
            execution.final_messages,
            execution.trajectory,
        )

    assert captured.value is error
    assert evaluator.remaining_evaluation_count == 1
    assert len(evaluator.calls) == 1


def test_runner_construction_preserves_dependencies_without_calling() -> None:
    execution_runner = StubExperimentRunner(AssertionError("unused"))
    evaluator = ConfigurableEvaluator(AssertionError("unused"))

    runner = EvaluatedExperimentRunner(
        cast(SingleTaskExperimentRunner, execution_runner),
        evaluator,
    )

    assert runner._experiment_runner is execution_runner
    assert runner._evaluator is evaluator
    assert execution_runner.calls == []
    assert evaluator.calls == []


def test_runner_passes_original_inputs_and_evidence_once() -> None:
    task = make_task()
    config = make_config()
    bundle = make_bundle()
    execution = make_execution(task=task)
    evaluation = TaskEvaluation(reward=0.75, completed=True)

    result, execution_runner, evaluator = run_with_stubs(
        execution,
        evaluation,
        config=config,
        task=task,
        bundle=bundle,
    )

    assert len(execution_runner.calls) == 1
    assert execution_runner.calls[0][0] is config
    assert execution_runner.calls[0][1] is task
    assert execution_runner.calls[0][2] is bundle
    assert len(evaluator.calls) == 1
    assert evaluator.calls[0][0] is task
    assert evaluator.calls[0][1] is execution.final_messages
    assert evaluator.calls[0][2] is execution.trajectory
    assert result.reward == 0.75


@pytest.mark.parametrize(
    "error",
    [
        ExperimentOrchestrationError("orchestration"),
        ExperimentValidationError("validation"),
        ModelClientError("model"),
        ToolExecutorError("tool"),
        AgentStepError("step"),
        AgentLoopError("loop"),
        AssertionError("assertion"),
        KeyboardInterrupt("interrupt"),
        SystemExit("exit"),
    ],
)
def test_execution_exceptions_propagate_without_evaluation_or_retry(
    error: BaseException,
) -> None:
    execution_runner = StubExperimentRunner(error)
    evaluator = ConfigurableEvaluator(TaskEvaluation(reward=0.0, completed=False))
    runner = EvaluatedExperimentRunner(
        cast(SingleTaskExperimentRunner, execution_runner),
        evaluator,
    )

    with pytest.raises(type(error)) as captured:
        runner.run(make_config(), make_task(), make_bundle())

    assert captured.value is error
    assert len(execution_runner.calls) == 1
    assert evaluator.calls == []


@pytest.mark.parametrize(
    "case",
    [
        "experiment_id",
        "task_identity",
        "variant",
        "step_count",
        "trajectory",
        "final_messages",
    ],
)
def test_invalid_execution_contract_is_rejected_before_evaluation(
    case: str,
) -> None:
    task = make_task()
    config = make_config()
    execution = make_execution(task=task)
    overrides: dict[str, object]
    if case == "experiment_id":
        overrides = {"experiment_id": "different"}
    elif case == "task_identity":
        overrides = {"task": make_task()}
    elif case == "variant":
        overrides = {"variant": ExperimentVariant.TONE_CASUAL}
    elif case == "step_count":
        overrides = {"step_count": config.max_steps + 1}
    elif case == "trajectory":
        overrides = {"trajectory": ()}
    else:
        overrides = {"final_messages": ()}
    invalid = ExecutionProxy(execution, **overrides)
    execution_runner = StubExperimentRunner(invalid)
    evaluator = ConfigurableEvaluator(TaskEvaluation(reward=1.0, completed=True))

    with pytest.raises(EvaluationContractError) as captured:
        EvaluatedExperimentRunner(
            cast(SingleTaskExperimentRunner, execution_runner),
            evaluator,
        ).run(config, task, make_bundle())

    assert str(captured.value) == EXECUTION_ERROR
    assert task.instruction not in str(captured.value)
    assert "SECRET USER MESSAGE" not in str(captured.value)
    assert evaluator.calls == []
    assert len(execution_runner.calls) == 1


@pytest.mark.parametrize("invalid", [{}, None, object()])
def test_invalid_evaluator_return_is_rejected_without_conversion(
    invalid: object,
) -> None:
    task = make_task()
    execution = make_execution(task=task)
    evaluator = ConfigurableEvaluator(invalid)

    with pytest.raises(EvaluationContractError) as captured:
        EvaluatedExperimentRunner(
            cast(SingleTaskExperimentRunner, StubExperimentRunner(execution)),
            evaluator,
        ).run(make_config(), task, make_bundle())

    assert str(captured.value) == EVALUATOR_ERROR
    assert repr(invalid) not in str(captured.value)
    assert len(evaluator.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        TaskEvaluatorError("evaluator failure"),
        AssertionError("fake failure"),
        KeyboardInterrupt("interrupt"),
        SystemExit("exit"),
    ],
)
def test_evaluator_exceptions_propagate_without_retry(
    error: BaseException,
) -> None:
    task = make_task()
    execution = make_execution(task=task)
    evaluator = ConfigurableEvaluator(error)

    with pytest.raises(type(error)) as captured:
        EvaluatedExperimentRunner(
            cast(SingleTaskExperimentRunner, StubExperimentRunner(execution)),
            evaluator,
        ).run(make_config(), task, make_bundle())

    assert captured.value is error
    assert len(evaluator.calls) == 1


def test_result_fields_map_from_execution_task_and_evaluation() -> None:
    task = make_task()
    execution = make_execution(
        task=task,
        variant=ExperimentVariant.TONE_CASUAL,
        reason=SingleTaskTerminationReason.MAX_STEPS,
    )
    evaluation = TaskEvaluation(
        reward=-2.75,
        completed=True,
        metadata={"judge": {"reason": "external"}},
    )
    before = execution

    result, _, _ = run_with_stubs(
        execution,
        evaluation,
        config=make_config(variant=ExperimentVariant.TONE_CASUAL),
        task=task,
    )

    assert result.experiment_id == execution.experiment_id
    assert result.variant is execution.variant
    assert result.environment is task.environment
    assert result.task_id == task.task_id
    assert result.reward == evaluation.reward
    assert result.completed is evaluation.completed
    assert result.steps == list(execution.trajectory)
    assert result.steps is not execution.trajectory
    assert all(
        actual is expected
        for actual, expected in zip(
            result.steps,
            execution.trajectory,
            strict=True,
        )
    )
    assert execution is before
    assert execution.completed is False


@pytest.mark.parametrize("business_completed", [True, False])
@pytest.mark.parametrize("interaction_completed", [True, False])
def test_business_and_interaction_completion_are_independent(
    business_completed: bool,
    interaction_completed: bool,
) -> None:
    task = make_task()
    reason = (
        SingleTaskTerminationReason.USER_DONE
        if interaction_completed
        else SingleTaskTerminationReason.MAX_STEPS
    )
    execution = make_execution(task=task, reason=reason)

    result, _, _ = run_with_stubs(
        execution,
        TaskEvaluation(
            reward=9.0 if business_completed else -4.0,
            completed=business_completed,
        ),
        task=task,
    )

    interaction = cast(dict[str, object], result.metadata["interaction"])
    assert result.completed is business_completed
    assert interaction["completed"] is interaction_completed
    assert result.reward == (9.0 if business_completed else -4.0)


def test_metadata_has_fixed_structure_and_deepcopy_isolation() -> None:
    task = make_task()
    execution = make_execution(task=task)
    evaluation = TaskEvaluation(
        reward=0.5,
        completed=False,
        metadata={"nested": {"values": [1, 2]}},
    )

    result, _, _ = run_with_stubs(execution, evaluation, task=task)

    assert set(result.metadata) == {"interaction", "evaluation"}
    interaction = cast(dict[str, object], result.metadata["interaction"])
    result_evaluation = cast(dict[str, object], result.metadata["evaluation"])
    assert interaction == {
        "completed": True,
        "termination_reason": "user_done",
        "agent_run_count": 1,
        "step_count": 1,
    }
    assert result_evaluation == evaluation.metadata
    assert result_evaluation is not evaluation.metadata
    assert "reward" not in result.metadata
    assert "completed" not in result_evaluation
    serialized = result.model_dump_json()
    for forbidden in (
        task.instruction,
        "SECRET USER MESSAGE",
        "api_key",
        "prompt_bundle",
        "tool_executor",
        "model_client",
        "environment_session",
    ):
        assert forbidden.lower() not in serialized.lower()

    evaluation_nested = cast(dict[str, object], evaluation.metadata["nested"])
    result_nested = cast(dict[str, object], result_evaluation["nested"])
    evaluation_values = cast(list[int], evaluation_nested["values"])
    result_values = cast(list[int], result_nested["values"])
    evaluation_values.append(3)
    assert result_values == [1, 2]
    result_values.append(4)
    assert evaluation_values == [1, 2, 3]


class RefusesDeepcopy:
    """Test-only metadata value that rejects safe copying."""

    def __deepcopy__(self, memo: dict[int, object]) -> object:
        raise ValueError("SENSITIVE COPY FAILURE")


def test_metadata_deepcopy_failure_uses_stable_contract_error() -> None:
    task = make_task()
    execution = make_execution(task=task)
    evaluation = TaskEvaluation(
        reward=0.0,
        completed=False,
        metadata={"uncopyable": RefusesDeepcopy()},
    )

    with pytest.raises(EvaluationContractError) as captured:
        run_with_stubs(execution, evaluation, task=task)

    assert str(captured.value) == METADATA_ERROR
    assert "SENSITIVE COPY FAILURE" not in str(captured.value)


def test_final_result_construction_failure_uses_contract_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    execution = make_execution(task=task)

    def fail_construction(**values: object) -> ExperimentResult:
        raise ValueError(f"SENSITIVE RESULT FAILURE: {values['task_id']}")

    monkeypatch.setattr(evaluation_module, "ExperimentResult", fail_construction)

    with pytest.raises(EvaluationContractError) as captured:
        run_with_stubs(
            execution,
            TaskEvaluation(reward=1.0, completed=True),
            task=task,
        )

    assert str(captured.value) == RESULT_ERROR
    assert "SENSITIVE RESULT FAILURE" not in str(captured.value)


def test_complete_offline_tool_chain_is_evaluated() -> None:
    task = make_task()
    bundle = make_bundle()
    received_arguments: list[dict[str, object]] = []

    def lookup(arguments: dict[str, object]) -> object:
        received_arguments.append(arguments)
        return {"answer": arguments["query"]}

    executor = LocalToolExecutor({"lookup": lookup})
    session = EnvironmentSession(
        task=task,
        tools=bundle.tools,
        tool_executor=executor,
    )
    provider = FakeEnvironmentProvider([session])
    simulator = FakeUserSimulator(
        [ConversationMessage(role=MessageRole.USER, content="Look up offline.")],
        [None],
    )
    tool_call = ModelToolCall(
        call_id="call-1",
        tool_name="lookup",
        arguments_json='{"query":"offline"}',
    )
    tool_response = make_response(
        "response-1",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[tool_call],
        ),
    )
    final_response = make_response(
        "response-2",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Offline lookup complete.",
        ),
    )
    model_client = FakeModelClient([tool_response, final_response])
    experiment_runner = SingleTaskExperimentRunner(
        model_client,
        provider,
        simulator,
    )
    evaluation = TaskEvaluation(
        reward=0.875,
        completed=True,
        metadata={"source": "memory"},
    )
    evaluator = FakeTaskEvaluator([evaluation])

    result = EvaluatedExperimentRunner(experiment_runner, evaluator).run(
        make_config(),
        task,
        bundle,
    )

    assert received_arguments == [{"query": "offline"}]
    assert len(model_client.requests) == 2
    assert len(evaluator.calls) == 1
    evaluated_task, evaluated_messages, evaluated_trajectory = evaluator.calls[0]
    assert evaluated_task is task
    assert len(evaluated_messages) == 5
    assert [message.role for message in evaluated_messages[-3:]] == [
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
        MessageRole.ASSISTANT,
    ]
    assert len(evaluated_trajectory) == 2
    assert result.reward == 0.875
    assert result.completed is True
    assert result.steps[0] is evaluated_trajectory[0]
    interaction = cast(dict[str, object], result.metadata["interaction"])
    assert interaction["completed"] is True
    assert interaction["step_count"] == 2
    assert result.metadata["evaluation"] == {"source": "memory"}


def test_runner_has_no_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    execution = make_execution(task=task)
    runner = EvaluatedExperimentRunner(
        cast(SingleTaskExperimentRunner, StubExperimentRunner(execution)),
        FakeTaskEvaluator([TaskEvaluation(reward=1.0, completed=True)]),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    result = runner.run(make_config(), task, make_bundle())

    assert result.completed is True


def test_runner_does_not_modify_global_random_state() -> None:
    task = make_task()
    execution = make_execution(task=task)
    state_before = random.getstate()

    run_with_stubs(
        execution,
        TaskEvaluation(reward=1.0, completed=True),
        task=task,
    )

    assert random.getstate() == state_before
