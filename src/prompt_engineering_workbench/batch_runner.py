"""Synchronous ordered orchestration for batch experiments."""

from dataclasses import dataclass

from prompt_engineering_workbench.analysis import (
    BatchExperimentSummary,
    summarize_experiment_results,
)
from prompt_engineering_workbench.evaluation import EvaluatedExperimentRunner
from prompt_engineering_workbench.exceptions import (
    BatchConfigurationError,
    BatchResultContractError,
)
from prompt_engineering_workbench.models import (
    ExperimentConfig,
    ExperimentResult,
    PromptBundle,
    TaskDefinition,
)
from prompt_engineering_workbench.persistence import (
    ExperimentArtifactPaths,
    ExperimentResultWriter,
)

_EMPTY_TASKS_ERROR = "Batch experiment requires at least one task."
_CONCURRENCY_ERROR = "Batch experiment requires concurrency=1."
_TASK_ORDER_ERROR = "Batch tasks must match config.task_ids in order."
_DUPLICATE_TASK_ERROR = "Batch task IDs must be unique."
_ENVIRONMENT_ERROR = "Batch task environment does not match experiment environment."
_RESULT_CONTRACT_ERROR = "Batch result does not match its requested task."


@dataclass(frozen=True, slots=True)
class BatchExperimentItem:
    """One successfully evaluated and persisted task in a batch."""

    task: TaskDefinition
    config: ExperimentConfig
    result: ExperimentResult
    artifacts: ExperimentArtifactPaths

    def __post_init__(self) -> None:
        if (
            self.config.task_ids != [self.task.task_id]
            or self.result.task_id != self.task.task_id
            or self.result.experiment_id != self.config.experiment_id
            or self.result.variant != self.config.variant
            or self.result.environment != self.config.environment
        ):
            raise ValueError("batch item fields must describe the same task")


@dataclass(frozen=True, slots=True)
class BatchExperimentResult:
    """Ordered successful items and summary for one batch configuration."""

    config: ExperimentConfig
    items: tuple[BatchExperimentItem, ...]
    summary: BatchExperimentSummary

    def __post_init__(self) -> None:
        if (
            not self.items
            or len(self.items) != self.summary.task_count
            or self.summary.experiment_id != self.config.experiment_id
            or self.summary.variant != self.config.variant
            or self.summary.environment != self.config.environment
            or tuple(item.task.task_id for item in self.items)
            != tuple(self.config.task_ids)
        ):
            raise ValueError("batch result fields are inconsistent")

    @property
    def results(self) -> tuple[ExperimentResult, ...]:
        """Return ordered original task results."""
        return tuple(item.result for item in self.items)

    @property
    def artifacts(self) -> tuple[ExperimentArtifactPaths, ...]:
        """Return ordered original artifact paths."""
        return tuple(item.artifacts for item in self.items)


class BatchExperimentRunner:
    """Run, validate, persist, and summarize tasks in deterministic order."""

    def __init__(
        self,
        experiment_runner: EvaluatedExperimentRunner,
        result_writer: ExperimentResultWriter,
    ) -> None:
        self._experiment_runner = experiment_runner
        self._result_writer = result_writer

    def run(
        self,
        config: ExperimentConfig,
        tasks: tuple[TaskDefinition, ...],
        prompt_bundle: PromptBundle,
    ) -> BatchExperimentResult:
        """Run every validated task once and fail fast on the first error."""
        _validate_batch_inputs(config, tasks)
        items: list[BatchExperimentItem] = []

        for task in tasks:
            child_config = _build_child_config(config, task)
            result = self._experiment_runner.run(
                child_config,
                task,
                prompt_bundle,
            )
            _validate_result(result, child_config, task, config)
            artifacts = self._result_writer.write(result)
            items.append(
                BatchExperimentItem(
                    task=task,
                    config=child_config,
                    result=result,
                    artifacts=artifacts,
                )
            )

        ordered_items = tuple(items)
        summary = summarize_experiment_results(
            experiment_id=config.experiment_id,
            variant=config.variant,
            environment=config.environment,
            results=tuple(item.result for item in ordered_items),
        )
        return BatchExperimentResult(
            config=config,
            items=ordered_items,
            summary=summary,
        )


def _validate_batch_inputs(
    config: ExperimentConfig,
    tasks: tuple[TaskDefinition, ...],
) -> None:
    if not tasks:
        raise BatchConfigurationError(_EMPTY_TASKS_ERROR)
    if config.concurrency != 1:
        raise BatchConfigurationError(_CONCURRENCY_ERROR)
    if len(tasks) != len(config.task_ids) or any(
        task.task_id != task_id
        for task, task_id in zip(tasks, config.task_ids, strict=False)
    ):
        raise BatchConfigurationError(_TASK_ORDER_ERROR)
    task_ids = [task.task_id for task in tasks]
    if len(config.task_ids) != len(set(config.task_ids)) or len(task_ids) != len(
        set(task_ids)
    ):
        raise BatchConfigurationError(_DUPLICATE_TASK_ERROR)
    if any(task.environment != config.environment for task in tasks):
        raise BatchConfigurationError(_ENVIRONMENT_ERROR)


def _build_child_config(
    config: ExperimentConfig,
    task: TaskDefinition,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"{config.experiment_id}::task::{task.task_id}",
        variant=config.variant,
        environment=config.environment,
        task_ids=[task.task_id],
        max_steps=config.max_steps,
        seed=config.seed,
        concurrency=1,
    )


def _validate_result(
    result: ExperimentResult,
    child_config: ExperimentConfig,
    task: TaskDefinition,
    batch_config: ExperimentConfig,
) -> None:
    if (
        result.experiment_id != child_config.experiment_id
        or result.task_id != task.task_id
        or result.environment != task.environment
        or result.environment != batch_config.environment
        or result.variant != batch_config.variant
    ):
        raise BatchResultContractError(_RESULT_CONTRACT_ERROR)
