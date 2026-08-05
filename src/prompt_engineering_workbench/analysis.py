"""Pure in-memory summary analysis for batch experiment results."""

import math
from dataclasses import dataclass

from prompt_engineering_workbench.exceptions import BatchAnalysisError
from prompt_engineering_workbench.models import (
    EnvironmentName,
    ExperimentResult,
    ExperimentVariant,
)

_INCONSISTENT_RESULTS_ERROR = "Batch results are inconsistent."
_REWARD_SUMMARY_ERROR = "Batch reward summary could not be computed safely."


@dataclass(frozen=True, slots=True)
class BatchExperimentSummary:
    """Finite aggregate statistics for one successful batch."""

    experiment_id: str
    variant: ExperimentVariant
    environment: EnvironmentName
    task_count: int
    completed_count: int
    completion_rate: float
    reward_total: float
    reward_mean: float
    reward_min: float
    reward_max: float

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must not be blank")
        if self.task_count <= 0:
            raise ValueError("task_count must be positive")
        if not 0 <= self.completed_count <= self.task_count:
            raise ValueError("completed_count must be within task_count")
        if not math.isfinite(self.completion_rate) or not (
            0.0 <= self.completion_rate <= 1.0
        ):
            raise ValueError("completion_rate must be finite and within zero and one")
        if not all(
            math.isfinite(value)
            for value in (
                self.reward_total,
                self.reward_mean,
                self.reward_min,
                self.reward_max,
            )
        ):
            raise ValueError("reward statistics must be finite")

    @property
    def incomplete_count(self) -> int:
        """Return the number of business-incomplete tasks."""
        return self.task_count - self.completed_count


def summarize_experiment_results(
    *,
    experiment_id: str,
    variant: ExperimentVariant,
    environment: EnvironmentName,
    results: tuple[ExperimentResult, ...],
) -> BatchExperimentSummary:
    """Summarize ordered task results without reading external artifacts."""
    if not results:
        raise BatchAnalysisError(_INCONSISTENT_RESULTS_ERROR)
    task_ids = [result.task_id for result in results]
    if any(
        result.variant != variant or result.environment != environment
        for result in results
    ) or len(task_ids) != len(set(task_ids)):
        raise BatchAnalysisError(_INCONSISTENT_RESULTS_ERROR)

    rewards = tuple(result.reward for result in results)
    try:
        reward_total = math.fsum(rewards)
        reward_mean = reward_total / len(results)
        reward_min = min(rewards)
        reward_max = max(rewards)
        if not all(
            math.isfinite(value)
            for value in (
                reward_total,
                reward_mean,
                reward_min,
                reward_max,
            )
        ):
            raise ValueError("reward summary is not finite")
    except (OverflowError, ValueError) as error:
        raise BatchAnalysisError(_REWARD_SUMMARY_ERROR) from error

    completed_count = sum(result.completed is True for result in results)
    return BatchExperimentSummary(
        experiment_id=experiment_id,
        variant=variant,
        environment=environment,
        task_count=len(results),
        completed_count=completed_count,
        completion_rate=completed_count / len(results),
        reward_total=reward_total,
        reward_mean=reward_mean,
        reward_min=reward_min,
        reward_max=reward_max,
    )
