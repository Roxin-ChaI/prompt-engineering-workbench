from collections.abc import Iterator
from pathlib import Path

import pytest

from prompt_engineering_workbench import (
    ConfigurationError,
    ConversationMessage,
    DeterministicTaskEvaluator,
    EnvironmentName,
    EnvironmentSession,
    ExperimentConfig,
    ExperimentOrchestrationError,
    ExperimentResult,
    ExperimentValidationError,
    ExperimentVariant,
    LocalTaskEnvironmentProvider,
    MessageRole,
    ModelClientError,
    ModelResponse,
    ModelTimeoutError,
    ModelToolCall,
    PromptBundle,
    PromptExperimentRunner,
    PromptExperimentRunnerClosedError,
    TaskDefinition,
    TaskEvaluation,
    TaskEvaluatorError,
    TaskInstructionUserSimulator,
    TaskSuccessCriteria,
    ToolDefinition,
    ToolParameter,
)
from prompt_engineering_workbench.tool_executor import LocalToolExecutor
from tests.fakes.fake_environment import FakeEnvironmentProvider
from tests.fakes.fake_model_client import FakeModelClient
from tests.fakes.fake_task_evaluator import FakeTaskEvaluator
from tests.fakes.fake_user_simulator import FakeUserSimulator


def make_task() -> TaskDefinition:
    return TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.AIRLINE,
        instruction="Complete the test task.",
    )


def make_bundle() -> PromptBundle:
    return PromptBundle(
        system_prompt="Be precise.",
        wiki_rules=("Follow the supplied task.",),
        tools=(),
    )


def make_config(
    *,
    variant: ExperimentVariant = ExperimentVariant.BASELINE,
    task_id: str = "task-1",
    environment: EnvironmentName = EnvironmentName.AIRLINE,
    concurrency: int = 1,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="experiment-1",
        variant=variant,
        environment=environment,
        task_ids=[task_id],
        max_steps=4,
        seed=7,
        concurrency=concurrency,
    )


def make_model_response() -> ModelResponse:
    return ModelResponse(
        response_id="response-1",
        model="deepseek-v4-flash",
        message=ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Final response.",
        ),
        finish_reason="stop",
    )


class RunnerDependencies:
    def __init__(
        self,
        *,
        model_error: ModelClientError | None = None,
        evaluation_error: TaskEvaluatorError | None = None,
    ) -> None:
        self.task = make_task()
        self.bundle = make_bundle()
        self.config = make_config()
        self.model_client = FakeModelClient(
            [make_model_response()],
            error=model_error,
        )
        self.environment_provider = FakeEnvironmentProvider(
            [
                EnvironmentSession(
                    task=self.task,
                    tools=self.bundle.tools,
                    tool_executor=LocalToolExecutor({}),
                )
            ]
        )
        self.user_simulator = FakeUserSimulator(
            [
                ConversationMessage(
                    role=MessageRole.USER,
                    content="Initial user message.",
                )
            ],
            [None],
        )
        self.evaluator = FakeTaskEvaluator(
            [TaskEvaluation(reward=1.0, completed=True)],
            error=evaluation_error,
        )
        self.runner = PromptExperimentRunner(
            self.model_client,
            self.environment_provider,
            self.user_simulator,
            self.evaluator,
        )

    def run(self) -> ExperimentResult:
        return self.runner.run(
            bundle=self.bundle,
            task=self.task,
            config=self.config,
        )


def test_runner_executes_existing_pipeline_once_and_returns_structured_result() -> None:
    dependencies = RunnerDependencies()

    result = dependencies.run()

    assert isinstance(result, ExperimentResult)
    assert result.experiment_id == dependencies.config.experiment_id
    assert result.variant is dependencies.config.variant
    assert result.environment is dependencies.task.environment
    assert result.task_id == dependencies.task.task_id
    assert len(dependencies.model_client.requests) == 1
    assert dependencies.environment_provider.calls == [dependencies.task]
    assert dependencies.environment_provider.calls[0] is dependencies.task
    assert dependencies.user_simulator.start_calls == [dependencies.task]
    assert len(dependencies.user_simulator.response_calls) == 1
    assert len(dependencies.evaluator.calls) == 1
    assert dependencies.evaluator.calls[0][0] is dependencies.task


def test_runner_integrates_production_local_task_environment_once() -> None:
    dependencies = RunnerDependencies()

    class RecordingLocalTaskEnvironmentProvider(LocalTaskEnvironmentProvider):
        def __init__(self) -> None:
            super().__init__(dependencies.bundle.tools, {})
            self.calls: list[TaskDefinition] = []

        def open(self, task: TaskDefinition) -> EnvironmentSession:
            self.calls.append(task)
            return super().open(task)

    environment_provider = RecordingLocalTaskEnvironmentProvider()
    runner = PromptExperimentRunner(
        dependencies.model_client,
        environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
    )

    result = runner.run(
        bundle=dependencies.bundle,
        task=dependencies.task,
        config=dependencies.config,
    )

    assert isinstance(result, ExperimentResult)
    assert environment_provider.calls == [dependencies.task]
    assert len(dependencies.model_client.requests) == 1
    assert len(dependencies.evaluator.calls) == 1


def test_runner_integrates_production_single_turn_user_simulation() -> None:
    dependencies = RunnerDependencies()
    runner = PromptExperimentRunner(
        dependencies.model_client,
        LocalTaskEnvironmentProvider(dependencies.bundle.tools, {}),
        TaskInstructionUserSimulator(),
        dependencies.evaluator,
    )

    result = runner.run(
        bundle=dependencies.bundle,
        task=dependencies.task,
        config=dependencies.config,
    )

    assert isinstance(result, ExperimentResult)
    assert len(dependencies.model_client.requests) == 1
    request = dependencies.model_client.requests[0]
    assert request.messages[1] == ConversationMessage(
        role=MessageRole.USER,
        content=dependencies.task.instruction,
    )
    assert result.metadata["interaction"] == {
        "completed": True,
        "termination_reason": "user_done",
        "agent_run_count": 1,
        "step_count": 1,
    }
    assert len(dependencies.evaluator.calls) == 1


@pytest.mark.parametrize("variant", list(ExperimentVariant))
def test_runner_integrates_all_production_components_for_every_variant(
    variant: ExperimentVariant,
) -> None:
    task = TaskDefinition(
        task_id="task-1",
        environment=EnvironmentName.AIRLINE,
        instruction="Find the Python REST API documentation.",
        success_criteria=TaskSuccessCriteria(
            required_response_substrings=("Python REST API",),
            forbidden_response_substrings=("not found",),
            required_tool_names=("lookup",),
            forbidden_tool_names=("delete",),
        ),
    )
    bundle = PromptBundle(
        system_prompt="Be precise.",
        wiki_rules=("Use the lookup tool before answering.",),
        tools=(
            ToolDefinition(
                name="lookup",
                description="Look up documentation.",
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
    model_client = FakeModelClient(
        [
            ModelResponse(
                response_id="response-tool",
                model="deepseek-v4-flash",
                message=ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=[
                        ModelToolCall(
                            call_id="call-1",
                            tool_name="lookup",
                            arguments_json='{"query":"Python REST API"}',
                        )
                    ],
                ),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                response_id="response-final",
                model="deepseek-v4-flash",
                message=ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    content="Python REST API documentation found.",
                ),
                finish_reason="stop",
            ),
        ]
    )
    provider = LocalTaskEnvironmentProvider(
        bundle.tools,
        {"lookup": lambda arguments: {"query": arguments["query"], "found": True}},
    )
    runner = PromptExperimentRunner(
        model_client,
        provider,
        TaskInstructionUserSimulator(),
        DeterministicTaskEvaluator(),
    )

    result = runner.run(
        bundle=bundle,
        task=task,
        config=make_config(variant=variant),
    )

    assert result.variant is variant
    assert result.reward == 1.0
    assert result.completed is True
    assert len(model_client.requests) == 2
    assert result.metadata["interaction"] == {
        "completed": True,
        "termination_reason": "user_done",
        "agent_run_count": 1,
        "step_count": 2,
    }
    assert result.metadata["evaluation"] == {
        "evaluation_type": "deterministic_constraint_satisfaction",
        "criteria_total": 5,
        "criteria_passed": 5,
        "criteria_failed": 0,
    }


@pytest.mark.parametrize("variant", list(ExperimentVariant))
def test_runner_preserves_every_existing_ablation_variant(
    variant: ExperimentVariant,
) -> None:
    dependencies = RunnerDependencies()
    dependencies.config = make_config(variant=variant)

    result = dependencies.run()

    assert result.variant is variant
    assert len(dependencies.model_client.requests) == 1
    assert len(dependencies.evaluator.calls) == 1


def test_runner_has_no_file_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dependencies = RunnerDependencies()
    monkeypatch.chdir(tmp_path)
    before = tuple(tmp_path.rglob("*"))

    result = dependencies.run()

    assert isinstance(result, ExperimentResult)
    assert tuple(tmp_path.rglob("*")) == before


def test_runner_close_is_idempotent_and_rejects_future_runs() -> None:
    dependencies = RunnerDependencies()

    dependencies.runner.close()
    dependencies.runner.close()

    with pytest.raises(PromptExperimentRunnerClosedError):
        dependencies.run()
    assert dependencies.environment_provider.calls == []
    assert dependencies.model_client.requests == []
    assert dependencies.evaluator.calls == []


def test_runner_does_not_close_external_model_client() -> None:
    class ClosableFakeModelClient(FakeModelClient):
        def __init__(self) -> None:
            super().__init__([make_model_response()])
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    dependencies = RunnerDependencies()
    model_client = ClosableFakeModelClient()
    runner = PromptExperimentRunner(
        model_client,
        dependencies.environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
    )

    runner.close()
    runner.close()

    assert model_client.close_calls == 0


def test_runner_closes_owned_model_client_exactly_once() -> None:
    class ClosableFakeModelClient(FakeModelClient):
        def __init__(self) -> None:
            super().__init__([make_model_response()])
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    dependencies = RunnerDependencies()
    model_client = ClosableFakeModelClient()
    runner = PromptExperimentRunner(
        model_client,
        dependencies.environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
        owns_model_client=True,
    )

    runner.close()
    runner.close()

    assert model_client.close_calls == 1
    with pytest.raises(PromptExperimentRunnerClosedError):
        runner.run(
            bundle=dependencies.bundle,
            task=dependencies.task,
            config=dependencies.config,
        )
    assert dependencies.environment_provider.calls == []
    assert model_client.requests == []
    assert dependencies.evaluator.calls == []


def test_runner_rejects_owned_model_client_without_close() -> None:
    dependencies = RunnerDependencies()

    with pytest.raises(ConfigurationError, match="must provide close"):
        PromptExperimentRunner(
            dependencies.model_client,
            dependencies.environment_provider,
            dependencies.user_simulator,
            dependencies.evaluator,
            owns_model_client=True,
        )


def test_runner_maps_owned_model_close_failure_and_stays_closed() -> None:
    close_error = RuntimeError("SENSITIVE OWNED CLOSE DETAIL")

    class FailingClosableModelClient(FakeModelClient):
        def __init__(self) -> None:
            super().__init__([make_model_response()])
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            raise close_error

    dependencies = RunnerDependencies()
    model_client = FailingClosableModelClient()
    runner = PromptExperimentRunner(
        model_client,
        dependencies.environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
        owns_model_client=True,
    )

    with pytest.raises(ModelClientError) as captured:
        runner.close()

    assert str(captured.value) == "Prompt experiment model client close failed."
    assert captured.value.__cause__ is close_error
    assert "SENSITIVE" not in str(captured.value)
    runner.close()
    assert model_client.close_calls == 1
    with pytest.raises(PromptExperimentRunnerClosedError):
        runner.run(
            bundle=dependencies.bundle,
            task=dependencies.task,
            config=dependencies.config,
        )


def test_runner_preserves_owned_model_client_close_error() -> None:
    close_error = ModelClientError("Stable model close error.")

    class FailingClosableModelClient(FakeModelClient):
        def close(self) -> None:
            raise close_error

    dependencies = RunnerDependencies()
    runner = PromptExperimentRunner(
        FailingClosableModelClient([make_model_response()]),
        dependencies.environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
        owns_model_client=True,
    )

    with pytest.raises(ModelClientError) as captured:
        runner.close()

    assert captured.value is close_error


@pytest.mark.parametrize(
    "dependency_index",
    range(4),
)
def test_runner_rejects_invalid_dependencies(dependency_index: int) -> None:
    dependencies = RunnerDependencies()
    values: list[object] = [
        dependencies.model_client,
        dependencies.environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
    ]
    values[dependency_index] = object()

    with pytest.raises(ConfigurationError):
        PromptExperimentRunner(*values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("config", "task"),
    [
        (make_config(task_id="other-task"), make_task()),
        (
            make_config(environment=EnvironmentName.RETAIL),
            make_task(),
        ),
        (make_config(concurrency=2), make_task()),
    ],
)
def test_runner_maps_invalid_inputs_before_execution(
    config: ExperimentConfig,
    task: TaskDefinition,
) -> None:
    dependencies = RunnerDependencies()

    with pytest.raises(ExperimentValidationError):
        dependencies.runner.run(
            bundle=dependencies.bundle,
            task=task,
            config=config,
        )
    assert dependencies.environment_provider.calls == []
    assert dependencies.model_client.requests == []
    assert dependencies.evaluator.calls == []


def test_runner_preserves_public_model_errors() -> None:
    error = ModelTimeoutError("Model request timed out.")
    dependencies = RunnerDependencies(model_error=error)

    with pytest.raises(ModelTimeoutError) as raised:
        dependencies.run()

    assert raised.value is error
    assert len(dependencies.model_client.requests) == 1
    assert dependencies.evaluator.calls == []


def test_runner_maps_unexpected_model_errors_to_public_boundary() -> None:
    class RaisingModelClient:
        def complete(self, request: object) -> ModelResponse:
            raise RuntimeError("SENSITIVE PROVIDER DETAIL")

    dependencies = RunnerDependencies()
    runner = PromptExperimentRunner(
        RaisingModelClient(),  # type: ignore[arg-type]
        dependencies.environment_provider,
        dependencies.user_simulator,
        dependencies.evaluator,
    )

    with pytest.raises(ModelClientError) as raised:
        runner.run(
            bundle=dependencies.bundle,
            task=dependencies.task,
            config=dependencies.config,
        )

    assert str(raised.value) == "Prompt experiment model execution failed."
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "SENSITIVE" not in str(raised.value)


def test_runner_preserves_public_evaluation_errors() -> None:
    error = TaskEvaluatorError("Evaluation failed.")
    dependencies = RunnerDependencies(evaluation_error=error)

    with pytest.raises(TaskEvaluatorError) as raised:
        dependencies.run()

    assert raised.value is error
    assert len(dependencies.model_client.requests) == 1
    assert len(dependencies.evaluator.calls) == 1


def test_runner_maps_unexpected_evaluation_errors_to_public_boundary() -> None:
    class RaisingEvaluator:
        def evaluate(self, *args: object) -> TaskEvaluation:
            raise RuntimeError("SENSITIVE EVALUATOR DETAIL")

    dependencies = RunnerDependencies()
    runner = PromptExperimentRunner(
        dependencies.model_client,
        dependencies.environment_provider,
        dependencies.user_simulator,
        RaisingEvaluator(),  # type: ignore[arg-type]
    )

    with pytest.raises(TaskEvaluatorError) as raised:
        runner.run(
            bundle=dependencies.bundle,
            task=dependencies.task,
            config=dependencies.config,
        )

    assert str(raised.value) == "Prompt experiment evaluation failed."
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "SENSITIVE" not in str(raised.value)


def test_runner_maps_unexpected_execution_errors_without_leaking_details() -> None:
    class RaisingEnvironmentProvider:
        def open(self, task: TaskDefinition) -> EnvironmentSession:
            raise RuntimeError("SENSITIVE INTERNAL DETAIL")

    dependencies = RunnerDependencies()
    runner = PromptExperimentRunner(
        dependencies.model_client,
        RaisingEnvironmentProvider(),
        dependencies.user_simulator,
        dependencies.evaluator,
    )

    with pytest.raises(ExperimentOrchestrationError) as raised:
        runner.run(
            bundle=dependencies.bundle,
            task=dependencies.task,
            config=dependencies.config,
        )

    assert str(raised.value) == "Prompt experiment execution failed."
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "SENSITIVE" not in str(raised.value)


@pytest.fixture(autouse=True)
def no_environment_or_network_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    def unexpected_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError("Public runner tests must remain offline")

    monkeypatch.setattr("builtins.open", unexpected_effect)
    monkeypatch.setattr("socket.create_connection", unexpected_effect)
    yield
