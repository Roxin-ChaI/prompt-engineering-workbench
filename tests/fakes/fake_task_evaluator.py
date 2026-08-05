"""Deterministic task evaluator fake."""

from prompt_engineering_workbench.exceptions import TaskEvaluatorError
from prompt_engineering_workbench.models import (
    ConversationMessage,
    TaskDefinition,
    TaskEvaluation,
    TrajectoryStep,
)

EvaluationCall = tuple[
    TaskDefinition,
    tuple[ConversationMessage, ...],
    tuple[TrajectoryStep, ...],
]


class FakeTaskEvaluator:
    """Return configured evaluations while preserving original inputs."""

    def __init__(
        self,
        evaluations: list[TaskEvaluation],
        *,
        error: TaskEvaluatorError | None = None,
    ) -> None:
        self._evaluations = list(evaluations)
        self._error = error
        self.calls: list[EvaluationCall] = []

    @property
    def remaining_evaluation_count(self) -> int:
        """Return the number of configured evaluations not yet returned."""
        return len(self._evaluations)

    def evaluate(
        self,
        task: TaskDefinition,
        messages: tuple[ConversationMessage, ...],
        trajectory: tuple[TrajectoryStep, ...],
    ) -> TaskEvaluation:
        """Record original inputs and return or raise the next outcome."""
        self.calls.append((task, messages, trajectory))
        if self._error is not None:
            raise self._error
        if not self._evaluations:
            raise AssertionError("FakeTaskEvaluator has no evaluations remaining.")
        return self._evaluations.pop(0)
