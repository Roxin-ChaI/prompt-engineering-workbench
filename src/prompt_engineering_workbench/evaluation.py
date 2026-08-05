"""Task evaluation boundary and final experiment result assembly."""

from copy import deepcopy
from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.exceptions import EvaluationContractError
from prompt_engineering_workbench.experiment_runner import (
    SingleTaskExperimentResult,
    SingleTaskExperimentRunner,
)
from prompt_engineering_workbench.models import (
    ConversationMessage,
    ExperimentConfig,
    ExperimentResult,
    PromptBundle,
    TaskDefinition,
    TaskEvaluation,
    TrajectoryStep,
)

_EXECUTION_CONTRACT_ERROR = (
    "Single-task execution result does not match the requested experiment."
)
_EVALUATOR_RETURN_ERROR = "Task evaluator must return a TaskEvaluation."
_METADATA_COPY_ERROR = "Evaluation metadata could not be copied safely."
_RESULT_CONSTRUCTION_ERROR = "Final experiment result could not be constructed safely."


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
