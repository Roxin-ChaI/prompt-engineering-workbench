"""Tests for pure in-memory batch experiment analysis."""

import math
import random
from dataclasses import FrozenInstanceError, fields

import pytest

from prompt_engineering_workbench.analysis import (
    BatchExperimentSummary,
    summarize_experiment_results,
)
from prompt_engineering_workbench.exceptions import BatchAnalysisError
from prompt_engineering_workbench.models import (
    EnvironmentName,
    ExperimentResult,
    ExperimentVariant,
)

INCONSISTENT_ERROR = "Batch results are inconsistent."
REWARD_ERROR = "Batch reward summary could not be computed safely."


def make_result(
    task_id: str,
    reward: float,
    completed: bool,
    *,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    environment: EnvironmentName = EnvironmentName.AIRLINE,
) -> ExperimentResult:
    """Build a minimal valid result for summary tests."""
    return ExperimentResult(
        experiment_id=f"batch::task::{task_id}",
        variant=variant,
        environment=environment,
        task_id=task_id,
        reward=reward,
        completed=completed,
        steps=[],
        metadata={"ignored": {"completed": not completed}},
    )


def make_summary(**overrides: object) -> BatchExperimentSummary:
    """Build a valid summary with selected overrides."""
    values: dict[str, object] = {
        "experiment_id": "batch",
        "variant": ExperimentVariant.BASELINE,
        "environment": EnvironmentName.AIRLINE,
        "task_count": 2,
        "completed_count": 1,
        "completion_rate": 0.5,
        "reward_total": 2.0,
        "reward_mean": 1.0,
        "reward_min": -1.0,
        "reward_max": 3.0,
    }
    values.update(overrides)
    return BatchExperimentSummary(**values)


def test_summary_is_frozen_slotted_complete_and_minimal() -> None:
    summary = make_summary()

    assert not hasattr(summary, "__dict__")
    assert {field.name for field in fields(BatchExperimentSummary)} == {
        "experiment_id",
        "variant",
        "environment",
        "task_count",
        "completed_count",
        "completion_rate",
        "reward_total",
        "reward_mean",
        "reward_min",
        "reward_max",
    }
    assert summary.incomplete_count == 1
    for forbidden in ("results", "trajectory", "metadata", "artifacts"):
        assert not hasattr(summary, forbidden)
    with pytest.raises(FrozenInstanceError):
        summary.task_count = 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"experiment_id": " "},
        {"task_count": 0},
        {"completed_count": -1},
        {"completed_count": 3},
        {"completion_rate": -0.1},
        {"completion_rate": 1.1},
        {"completion_rate": float("nan")},
        {"reward_total": float("inf")},
        {"reward_mean": float("-inf")},
        {"reward_min": float("nan")},
        {"reward_max": float("inf")},
    ],
)
def test_summary_rejects_invalid_counts_rates_and_rewards(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        make_summary(**overrides)


@pytest.mark.parametrize(
    ("results", "completed_count", "total", "mean", "minimum", "maximum"),
    [
        ((make_result("one", -2.5, True),), 1, -2.5, -2.5, -2.5, -2.5),
        (
            (
                make_result("one", -2.0, True),
                make_result("two", 5.0, False),
                make_result("three", 1.5, True),
            ),
            2,
            4.5,
            1.5,
            -2.0,
            5.0,
        ),
        (
            (make_result("one", 2.0, False), make_result("two", 4.0, False)),
            0,
            6.0,
            3.0,
            2.0,
            4.0,
        ),
    ],
)
def test_summary_computes_business_completion_and_exact_rewards(
    results: tuple[ExperimentResult, ...],
    completed_count: int,
    total: float,
    mean: float,
    minimum: float,
    maximum: float,
) -> None:
    before = tuple(result.model_dump(mode="python") for result in results)

    summary = summarize_experiment_results(
        experiment_id="batch",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        results=results,
    )

    assert summary.task_count == len(results)
    assert summary.completed_count == completed_count
    assert summary.completion_rate == completed_count / len(results)
    assert summary.reward_total == total
    assert summary.reward_mean == mean
    assert summary.reward_min == minimum
    assert summary.reward_max == maximum
    assert tuple(result.model_dump(mode="python") for result in results) == before


@pytest.mark.parametrize("case", ["empty", "variant", "environment", "duplicate"])
def test_inconsistent_results_are_rejected_without_repair(case: str) -> None:
    results: tuple[ExperimentResult, ...]
    if case == "empty":
        results = ()
    elif case == "variant":
        results = (
            make_result(
                "one",
                1.0,
                True,
                variant=ExperimentVariant.TONE_CASUAL,
            ),
        )
    elif case == "environment":
        results = (
            make_result(
                "one",
                1.0,
                True,
                environment=EnvironmentName.RETAIL,
            ),
        )
    else:
        results = (
            make_result("same", 1.0, True),
            make_result("same", 2.0, False),
        )

    with pytest.raises(BatchAnalysisError) as captured:
        summarize_experiment_results(
            experiment_id="batch",
            variant=ExperimentVariant.BASELINE,
            environment=EnvironmentName.AIRLINE,
            results=results,
        )

    assert str(captured.value) == INCONSISTENT_ERROR
    assert "same" not in str(captured.value)


def test_reward_overflow_uses_stable_analysis_error() -> None:
    largest = float.fromhex("0x1.fffffffffffffp+1023")
    results = (
        make_result("one", largest, True),
        make_result("two", largest, False),
    )

    with pytest.raises(BatchAnalysisError) as captured:
        summarize_experiment_results(
            experiment_id="batch",
            variant=ExperimentVariant.BASELINE,
            environment=EnvironmentName.AIRLINE,
            results=results,
        )

    assert str(captured.value) == REWARD_ERROR
    assert isinstance(captured.value.__cause__, (OverflowError, ValueError))


def test_analysis_does_not_modify_global_random_state() -> None:
    results = (make_result("one", math.pi, True),)
    state_before = random.getstate()

    summarize_experiment_results(
        experiment_id="batch",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        results=results,
    )

    assert random.getstate() == state_before
