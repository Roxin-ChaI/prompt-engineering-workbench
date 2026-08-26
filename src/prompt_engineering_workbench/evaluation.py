"""Task evaluation boundary and final experiment result assembly."""

from copy import deepcopy
from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.exceptions import (
    EvaluationContractError,
    TaskEvaluatorError,
)
from prompt_engineering_workbench.experiment_runner import (
    SingleTaskExperimentResult,
    SingleTaskExperimentRunner,
)
from prompt_engineering_workbench.models import (
    ConversationMessage,
    ExperimentConfig,
    ExperimentResult,
    MessageRole,
    PromptBundle,
    TaskDefinition,
    TaskEvaluation,
    TaskSuccessCriteria,
    TrajectoryStep,
)

_EXECUTION_CONTRACT_ERROR = (
    "Single-task execution result does not match the requested experiment."
)
_EVALUATOR_RETURN_ERROR = "Task evaluator must return a TaskEvaluation."
_METADATA_COPY_ERROR = "Evaluation metadata could not be copied safely."
_RESULT_CONSTRUCTION_ERROR = "Final experiment result could not be constructed safely."
_MISSING_CRITERIA_ERROR = (
    "Deterministic task evaluation requires explicit success criteria."
)
_EVIDENCE_CONTRACT_ERROR = "Deterministic task evaluation received invalid evidence."
_DETERMINISTIC_EVALUATION_ERROR = "Deterministic task evaluation failed."


@runtime_checkable
class TaskEvaluator(Protocol):
    """Evaluate the final in-memory evidence for one task."""

    def evaluate(
        self,
        task: TaskDefinition,
        messages: tuple[ConversationMessage, ...],
        trajectory: tuple[TrajectoryStep, ...],
    ) -> TaskEvaluation:
        """Return the externally assessed task outcome."""
        ...


class DeterministicTaskEvaluator:
    """Evaluate explicit task constraints without model or environment access."""

    def evaluate(
        self,
        task: TaskDefinition,
        messages: tuple[ConversationMessage, ...],
        trajectory: tuple[TrajectoryStep, ...],
    ) -> TaskEvaluation:
        """Return binary constraint-satisfaction evidence for one task."""
        _validate_evaluation_inputs(task, messages, trajectory)
        criteria = task.success_criteria
        if criteria is None:
            raise EvaluationContractError(_MISSING_CRITERIA_ERROR)

        try:
            outcomes = _evaluate_criteria(criteria, messages, trajectory)
            passed_count = sum(outcomes)
            completed = passed_count == len(outcomes)
            return TaskEvaluation(
                reward=1.0 if completed else 0.0,
                completed=completed,
                metadata={
                    "evaluation_type": "deterministic_constraint_satisfaction",
                    "criteria_total": len(outcomes),
                    "criteria_passed": passed_count,
                    "criteria_failed": len(outcomes) - passed_count,
                },
            )
        except TaskEvaluatorError:
            raise
        except Exception as error:
            raise TaskEvaluatorError(_DETERMINISTIC_EVALUATION_ERROR) from error


class EvaluatedExperimentRunner:
    """Run one injected experiment and evaluate its final evidence."""

    def __init__(
        self,
        experiment_runner: SingleTaskExperimentRunner,
        evaluator: TaskEvaluator,
    ) -> None:
        self._experiment_runner = experiment_runner
        self._evaluator = evaluator

    def run(
        self,
        config: ExperimentConfig,
        task: TaskDefinition,
        prompt_bundle: PromptBundle,
    ) -> ExperimentResult:
        """Execute and evaluate one task without external persistence."""
        execution = self._experiment_runner.run(
            config,
            task,
            prompt_bundle,
        )
        self._validate_execution(execution, config, task)

        evaluation = self._evaluator.evaluate(
            task,
            execution.final_messages,
            execution.trajectory,
        )
        if not isinstance(evaluation, TaskEvaluation):
            raise EvaluationContractError(_EVALUATOR_RETURN_ERROR)

        try:
            evaluation_metadata = deepcopy(evaluation.metadata)
        except Exception as error:
            raise EvaluationContractError(_METADATA_COPY_ERROR) from error

        metadata: dict[str, object] = {
            "interaction": {
                "completed": execution.completed,
                "termination_reason": execution.termination_reason.value,
                "agent_run_count": len(execution.agent_runs),
                "step_count": execution.step_count,
            },
            "evaluation": evaluation_metadata,
        }
        try:
            return ExperimentResult(
                experiment_id=execution.experiment_id,
                variant=execution.variant,
                environment=task.environment,
                task_id=task.task_id,
                reward=evaluation.reward,
                completed=evaluation.completed,
                steps=list(execution.trajectory),
                metadata=metadata,
            )
        except Exception as error:
            raise EvaluationContractError(_RESULT_CONSTRUCTION_ERROR) from error

    @staticmethod
    def _validate_execution(
        execution: SingleTaskExperimentResult,
        config: ExperimentConfig,
        task: TaskDefinition,
    ) -> None:
        if (
            execution.experiment_id != config.experiment_id
            or execution.task is not task
            or execution.variant != config.variant
            or execution.step_count > config.max_steps
            or not execution.trajectory
            or not execution.final_messages
        ):
            raise EvaluationContractError(_EXECUTION_CONTRACT_ERROR)


def _validate_evaluation_inputs(
    task: TaskDefinition,
    messages: tuple[ConversationMessage, ...],
    trajectory: tuple[TrajectoryStep, ...],
) -> None:
    if (
        not isinstance(task, TaskDefinition)
        or not isinstance(messages, tuple)
        or not messages
        or not all(isinstance(message, ConversationMessage) for message in messages)
        or not isinstance(trajectory, tuple)
        or not trajectory
        or not all(isinstance(step, TrajectoryStep) for step in trajectory)
    ):
        raise EvaluationContractError(_EVIDENCE_CONTRACT_ERROR)


def _evaluate_criteria(
    criteria: TaskSuccessCriteria,
    messages: tuple[ConversationMessage, ...],
    trajectory: tuple[TrajectoryStep, ...],
) -> tuple[bool, ...]:
    final_response = _final_assistant_response(messages)
    tool_names = tuple(
        record.tool_name for step in trajectory for record in step.tool_calls
    )
    outcomes: list[bool] = []

    if criteria.require_final_response:
        outcomes.append(final_response is not None)
    if criteria.exact_response is not None:
        outcomes.append(
            final_response is not None
            and final_response == _normalize_response(criteria.exact_response)
        )
    outcomes.extend(
        final_response is not None and _normalize_response(required) in final_response
        for required in criteria.required_response_substrings
    )
    outcomes.extend(
        final_response is None or _normalize_response(forbidden) not in final_response
        for forbidden in criteria.forbidden_response_substrings
    )
    outcomes.extend(
        required_tool in tool_names for required_tool in criteria.required_tool_names
    )
    outcomes.extend(
        forbidden_tool not in tool_names
        for forbidden_tool in criteria.forbidden_tool_names
    )
    return tuple(outcomes)


def _final_assistant_response(
    messages: tuple[ConversationMessage, ...],
) -> str | None:
    for message in reversed(messages):
        if message.role is MessageRole.ASSISTANT:
            if message.content is None or not message.content.strip():
                return None
            return _normalize_response(message.content)
    return None


def _normalize_response(value: str) -> str:
    return value.strip().casefold()
