"""Offline tests for ordered batch experiment orchestration."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

import pytest

from prompt_engineering_workbench.batch_runner import (
    BatchExperimentItem,
    BatchExperimentResult,
    BatchExperimentRunner,
)
from prompt_engineering_workbench.environment import EnvironmentSession
from prompt_engineering_workbench.evaluation import EvaluatedExperimentRunner
from prompt_engineering_workbench.exceptions import (
    BatchConfigurationError,
    BatchResultContractError,
    ModelClientError,
    ResultWriteError,
)
from prompt_engineering_workbench.experiment_runner import SingleTaskExperimentRunner
from prompt_engineering_workbench.models import (
    ConversationMessage,
    EnvironmentName,
    ExperimentConfig,
    ExperimentResult,
    ExperimentVariant,
    MessageRole,
    ModelResponse,
    PromptBundle,
    TaskDefinition,
    TaskEvaluation,
)
from prompt_engineering_workbench.persistence import (
    ExperimentArtifactPaths,
    ExperimentResultWriter,
    JsonExperimentResultWriter,
)
from tests.fakes.fake_environment import FakeEnvironmentProvider
from tests.fakes.fake_model_client import FakeModelClient
from tests.fakes.fake_result_writer import FakeExperimentResultWriter
from tests.fakes.fake_task_evaluator import FakeTaskEvaluator
from tests.fakes.fake_tool_executor import FakeToolExecutor
from tests.fakes.fake_user_simulator import FakeUserSimulator

EMPTY_ERROR = "Batch experiment requires at least one task."
CONCURRENCY_ERROR = "Batch experiment requires concurrency=1."
ORDER_ERROR = "Batch tasks must match config.task_ids in order."
DUPLICATE_ERROR = "Batch task IDs must be unique."
ENVIRONMENT_ERROR = "Batch task environment does not match experiment environment."
RESULT_ERROR = "Batch result does not match its requested task."


def make_task(
    task_id: str,
    environment: EnvironmentName = EnvironmentName.AIRLINE,
) -> TaskDefinition:
    return TaskDefinition(
        task_id=task_id,
        environment=environment,
        instruction=f"Instruction for {task_id}",
    )


def make_config(
    task_ids: list[str] | None = None,
    *,
    concurrency: int = 1,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="batch-one",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        task_ids=task_ids or ["one", "two"],
        max_steps=7,
        seed=19,
        concurrency=concurrency,
    )


def make_bundle() -> PromptBundle:
    return PromptBundle(
        system_prompt="Be precise.",
        wiki_rules=("One rule.",),
        tools=(),
    )


def make_result(
    task_id: str,
    *,
    experiment_id: str | None = None,
    environment: EnvironmentName = EnvironmentName.AIRLINE,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    reward: float = 1.0,
    completed: bool = True,
) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=experiment_id or f"batch-one::task::{task_id}",
        variant=variant,
        environment=environment,
        task_id=task_id,
        reward=reward,
        completed=completed,
        steps=[],
        metadata={"ignored_completed": not completed},
    )


def make_artifacts(name: str) -> ExperimentArtifactPaths:
    directory = Path("results") / name
    return ExperimentArtifactPaths(
        directory=directory,
        result_path=directory / "result.json",
        trajectory_path=directory / "trajectory.json",
    )


class RecordingEvaluatedRunner:
    """Return or raise configured outcomes while recording original inputs."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[tuple[ExperimentConfig, TaskDefinition, PromptBundle]] = []

    def run(
        self,
        config: ExperimentConfig,
        task: TaskDefinition,
        prompt_bundle: PromptBundle,
    ) -> ExperimentResult:
        self.calls.append((config, task, prompt_bundle))
        if not self._outcomes:
            raise AssertionError("no runner outcomes remaining")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return cast(ExperimentResult, outcome)


class RecordingWriter:
    """Return or raise configured outcomes while recording result identity."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[ExperimentResult] = []

    def write(self, result: ExperimentResult) -> ExperimentArtifactPaths:
        self.calls.append(result)
        if not self._outcomes:
            raise AssertionError("no writer outcomes remaining")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return cast(ExperimentArtifactPaths, outcome)


def make_batch_runner(
    runner: RecordingEvaluatedRunner,
    writer: RecordingWriter | FakeExperimentResultWriter,
) -> BatchExperimentRunner:
    return BatchExperimentRunner(
        cast(EvaluatedExperimentRunner, runner),
        cast(ExperimentResultWriter, writer),
    )


def test_item_and_batch_result_are_frozen_slotted_and_preserve_identity() -> None:
    task = make_task("one")
    config = make_config(["one"])
    child = ExperimentConfig(
        experiment_id="batch-one::task::one",
        variant=config.variant,
        environment=config.environment,
        task_ids=["one"],
        max_steps=config.max_steps,
        seed=config.seed,
        concurrency=1,
    )
    result = make_result("one")
    artifacts = make_artifacts("one")
    item = BatchExperimentItem(task, child, result, artifacts)
    from prompt_engineering_workbench.analysis import summarize_experiment_results

    summary = summarize_experiment_results(
        experiment_id=config.experiment_id,
        variant=config.variant,
        environment=config.environment,
        results=(result,),
    )
    batch = BatchExperimentResult(config, (item,), summary)

    assert not hasattr(item, "__dict__")
    assert not hasattr(batch, "__dict__")
    assert item.task is task
    assert item.config is child
    assert item.result is result
    assert item.artifacts is artifacts
    assert batch.config is config
    assert batch.results == (result,)
    assert batch.results[0] is result
    assert batch.artifacts[0] is artifacts
    with pytest.raises(FrozenInstanceError):
        item.task = make_task("other")


def test_dataclass_contracts_reject_inconsistent_fields() -> None:
    task = make_task("one")
    child = make_config(["one"])
    result = make_result("one")
    artifacts = make_artifacts("one")

    with pytest.raises(ValueError):
        BatchExperimentItem(task, child, result, artifacts)


def test_constructor_preserves_dependencies_without_calls() -> None:
    runner = RecordingEvaluatedRunner([])
    writer = RecordingWriter([])
    batch_runner = make_batch_runner(runner, writer)

    assert batch_runner._experiment_runner is runner
    assert batch_runner._result_writer is writer
    assert runner.calls == []
    assert writer.calls == []


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("empty", EMPTY_ERROR),
        ("concurrency", CONCURRENCY_ERROR),
        ("count", ORDER_ERROR),
        ("order", ORDER_ERROR),
        ("duplicate", DUPLICATE_ERROR),
        ("environment", ENVIRONMENT_ERROR),
    ],
)
def test_invalid_batch_inputs_fail_before_dependencies(
    case: str,
    expected: str,
) -> None:
    tasks = (make_task("one"), make_task("two"))
    config = make_config()
    if case == "empty":
        tasks = ()
    elif case == "concurrency":
        config.concurrency = 2
    elif case == "count":
        tasks = (tasks[0],)
    elif case == "order":
        tasks = (tasks[1], tasks[0])
    elif case == "duplicate":
        config.task_ids[:] = ["one", "one"]
        tasks = (tasks[0], make_task("one"))
    else:
        tasks = (tasks[0], make_task("two", EnvironmentName.RETAIL))
    config_before = config.model_dump(mode="python")
    tasks_before = tuple(task.model_dump(mode="python") for task in tasks)
    runner = RecordingEvaluatedRunner([])
    writer = RecordingWriter([])

    with pytest.raises(BatchConfigurationError) as captured:
        make_batch_runner(runner, writer).run(config, tasks, make_bundle())

    assert str(captured.value) == expected
    assert runner.calls == []
    assert writer.calls == []
    assert config.model_dump(mode="python") == config_before
    assert tuple(task.model_dump(mode="python") for task in tasks) == tasks_before


def test_ordered_run_derives_valid_child_configs_and_preserves_identity() -> None:
    tasks = (make_task("one"), make_task("two"))
    config = make_config()
    bundle = make_bundle()
    results = (
        make_result("one", reward=-2.0, completed=True),
        make_result("two", reward=5.0, completed=False),
    )
    artifacts = (make_artifacts("one"), make_artifacts("two"))
    runner = RecordingEvaluatedRunner(list(results))
    writer = RecordingWriter(list(artifacts))

    batch = make_batch_runner(runner, writer).run(config, tasks, bundle)

    assert batch.config is config
    assert [call[1] for call in runner.calls] == list(tasks)
    assert all(call[2] is bundle for call in runner.calls)
    assert [call[0].experiment_id for call in runner.calls] == [
        "batch-one::task::one",
        "batch-one::task::two",
    ]
    assert [call[0].task_ids for call in runner.calls] == [["one"], ["two"]]
    assert runner.calls[0][0] is not runner.calls[1][0]
    for child in (call[0] for call in runner.calls):
        assert child.variant is config.variant
        assert child.environment is config.environment
        assert child.seed == config.seed
        assert child.max_steps == config.max_steps
        assert child.concurrency == 1
    assert writer.calls == list(results)
    assert all(
        actual is expected
        for actual, expected in zip(writer.calls, results, strict=True)
    )
    assert batch.results == results
    assert all(
        actual is expected
        for actual, expected in zip(batch.artifacts, artifacts, strict=True)
    )
    assert batch.summary.completed_count == 1
    assert batch.summary.completion_rate == 0.5
    assert batch.summary.reward_total == 3.0
    assert batch.summary.reward_mean == 1.5
    assert batch.summary.reward_min == -2.0
    assert batch.summary.reward_max == 5.0
    assert config.experiment_id == "batch-one"


@pytest.mark.parametrize(
    "case",
    ["experiment_id", "task_id", "environment", "variant"],
)
def test_result_contract_failure_stops_before_write(case: str) -> None:
    tasks = (make_task("one"), make_task("two"))
    values: dict[str, object] = {}
    if case == "experiment_id":
        values["experiment_id"] = "wrong"
    elif case == "task_id":
        values["task_id"] = "wrong"
    elif case == "environment":
        values["environment"] = EnvironmentName.RETAIL
    else:
        values["variant"] = ExperimentVariant.TONE_CASUAL
    if case == "task_id":
        invalid = make_result(
            "wrong",
            experiment_id="batch-one::task::one",
        )
    else:
        invalid = make_result("one", **values)
    runner = RecordingEvaluatedRunner([invalid, make_result("two")])
    writer = RecordingWriter([make_artifacts("one")])

    with pytest.raises(BatchResultContractError) as captured:
        make_batch_runner(runner, writer).run(make_config(), tasks, make_bundle())

    assert str(captured.value) == RESULT_ERROR
    assert "wrong" not in str(captured.value)
    assert len(runner.calls) == 1
    assert writer.calls == []


@pytest.mark.parametrize(
    "error",
    [
        ModelClientError("model"),
        AssertionError("assertion"),
        KeyboardInterrupt("stop"),
        SystemExit("stop"),
    ],
)
def test_runner_failure_propagates_and_stops_later_tasks(
    error: BaseException,
) -> None:
    tasks = (make_task("one"), make_task("two"))
    runner = RecordingEvaluatedRunner([error, make_result("two")])
    writer = RecordingWriter([])

    with pytest.raises(type(error)) as captured:
        make_batch_runner(runner, writer).run(make_config(), tasks, make_bundle())

    assert captured.value is error
    assert len(runner.calls) == 1
    assert writer.calls == []


def test_writer_failure_preserves_previous_success_and_fails_fast() -> None:
    tasks = (make_task("one"), make_task("two"))
    results = (make_result("one"), make_result("two"))
    error = ResultWriteError("write failure")
    runner = RecordingEvaluatedRunner(list(results))
    writer = RecordingWriter([make_artifacts("one"), error])

    with pytest.raises(ResultWriteError) as captured:
        make_batch_runner(runner, writer).run(make_config(), tasks, make_bundle())

    assert captured.value is error
    assert len(runner.calls) == 2
    assert writer.calls == list(results)


def test_complete_two_task_offline_batch_persists_and_summarizes(
    tmp_path: Path,
) -> None:
    tasks = (make_task("one"), make_task("two"))
    bundle = make_bundle()
    sessions = [
        EnvironmentSession(task, bundle.tools, FakeToolExecutor([])) for task in tasks
    ]
    provider = FakeEnvironmentProvider(sessions)
    simulator = FakeUserSimulator(
        [
            ConversationMessage(role=MessageRole.USER, content="First."),
            ConversationMessage(role=MessageRole.USER, content="Second."),
        ],
        [None, None],
    )
    model_client = FakeModelClient(
        [
            ModelResponse(
                response_id="one",
                model="offline",
                message=ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    content="Done one.",
                ),
            ),
            ModelResponse(
                response_id="two",
                model="offline",
                message=ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    content="Done two.",
                ),
            ),
        ]
    )
    evaluator = FakeTaskEvaluator(
        [
            TaskEvaluation(reward=-1.0, completed=True),
            TaskEvaluation(reward=3.0, completed=False),
        ]
    )
    evaluated = EvaluatedExperimentRunner(
        SingleTaskExperimentRunner(model_client, provider, simulator),
        evaluator,
    )
    writer = JsonExperimentResultWriter(tmp_path)

    batch = BatchExperimentRunner(evaluated, writer).run(
        make_config(),
        tasks,
        bundle,
    )

    assert [item.task for item in batch.items] == list(tasks)
    assert [item.config.experiment_id for item in batch.items] == [
        "batch-one::task::one",
        "batch-one::task::two",
    ]
    assert all(item.artifacts.result_path.is_file() for item in batch.items)
    assert all(item.artifacts.trajectory_path.is_file() for item in batch.items)
    assert batch.summary.task_count == 2
    assert batch.summary.completed_count == 1
    assert batch.summary.reward_total == 2.0
    assert len(model_client.requests) == 2
    assert len(evaluator.calls) == 2
