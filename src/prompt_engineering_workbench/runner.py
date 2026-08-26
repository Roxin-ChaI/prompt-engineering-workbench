"""Stable in-memory runner for one prompt experiment."""

from typing import Protocol, cast, runtime_checkable

from prompt_engineering_workbench.environment import EnvironmentProvider
from prompt_engineering_workbench.evaluation import (
    EvaluatedExperimentRunner,
    TaskEvaluator,
)
from prompt_engineering_workbench.exceptions import (
    ConfigurationError,
    ExperimentOrchestrationError,
    ExperimentValidationError,
    ModelClientError,
    PromptEngineeringWorkbenchError,
    PromptExperimentRunnerClosedError,
    TaskEvaluatorError,
)
from prompt_engineering_workbench.experiment_runner import (
    SingleTaskExperimentRunner,
)
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    ExperimentConfig,
    ExperimentResult,
    ModelRequest,
    ModelResponse,
    PromptBundle,
    TaskDefinition,
    TaskEvaluation,
    TrajectoryStep,
)
from prompt_engineering_workbench.user_simulator import UserSimulator

_DEPENDENCY_ERROR = "Prompt experiment dependencies are invalid."
_INPUT_TYPE_ERROR = "Prompt experiment inputs use invalid types."
_TASK_ERROR = "Prompt experiment config must select exactly the requested task."
_ENVIRONMENT_ERROR = "Prompt experiment config and task environments must match."
_CONCURRENCY_ERROR = "Prompt experiment runner requires concurrency=1."
_MODEL_ERROR = "Prompt experiment model execution failed."
_EVALUATION_ERROR = "Prompt experiment evaluation failed."
_EXECUTION_ERROR = "Prompt experiment execution failed."
_CLOSED_ERROR = "Prompt experiment runner is closed."
_OWNED_MODEL_CLIENT_ERROR = "Owned model client must provide close()."
_MODEL_CLOSE_ERROR = "Prompt experiment model client close failed."


@runtime_checkable
class _Closable(Protocol):
    def close(self) -> None:
        """Close one owned resource."""
        ...


class PromptExperimentRunner:
    """Execute one evaluated experiment through externally owned dependencies."""

    def __init__(
        self,
        model_client: ModelClient,
        environment_provider: EnvironmentProvider,
        user_simulator: UserSimulator,
        evaluator: TaskEvaluator,
        *,
        owns_model_client: bool = False,
    ) -> None:
        if not (
            isinstance(model_client, ModelClient)
            and isinstance(environment_provider, EnvironmentProvider)
            and isinstance(user_simulator, UserSimulator)
            and isinstance(evaluator, TaskEvaluator)
        ):
            raise ConfigurationError(_DEPENDENCY_ERROR)
        if type(owns_model_client) is not bool:
            raise ConfigurationError(_DEPENDENCY_ERROR)
        if owns_model_client and not isinstance(model_client, _Closable):
            raise ConfigurationError(_OWNED_MODEL_CLIENT_ERROR)

        experiment_runner = SingleTaskExperimentRunner(
            model_client=_BoundedModelClient(model_client),
            environment_provider=environment_provider,
            user_simulator=user_simulator,
        )
        self._runner = EvaluatedExperimentRunner(
            experiment_runner,
            _BoundedTaskEvaluator(evaluator),
        )
        self._closed = False
        self._owned_model_client = (
            cast(_Closable, model_client) if owns_model_client else None
        )

    def run(
        self,
        *,
        bundle: PromptBundle,
        task: TaskDefinition,
        config: ExperimentConfig,
    ) -> ExperimentResult:
        """Run one experiment once and return its in-memory structured result."""
        if self._closed:
            raise PromptExperimentRunnerClosedError(_CLOSED_ERROR)
        _validate_inputs(bundle=bundle, task=task, config=config)

        try:
            return self._runner.run(config, task, bundle)
        except PromptEngineeringWorkbenchError:
            raise
        except Exception as error:
            raise ExperimentOrchestrationError(_EXECUTION_ERROR) from error

    def close(self) -> None:
        """Close this runner and any explicitly owned model client exactly once."""
        if self._closed:
            return
        self._closed = True
        owned_model_client = self._owned_model_client
        self._owned_model_client = None
        if owned_model_client is None:
            return
        try:
            owned_model_client.close()
        except ModelClientError:
            raise
        except Exception as error:
            raise ModelClientError(_MODEL_CLOSE_ERROR) from error


class _BoundedModelClient:
    def __init__(self, model_client: ModelClient) -> None:
        self._model_client = model_client

    def complete(self, request: ModelRequest) -> ModelResponse:
        try:
            return self._model_client.complete(request)
        except ModelClientError:
            raise
        except Exception as error:
            raise ModelClientError(_MODEL_ERROR) from error


class _BoundedTaskEvaluator:
    def __init__(self, evaluator: TaskEvaluator) -> None:
        self._evaluator = evaluator

    def evaluate(
        self,
        task: TaskDefinition,
        messages: tuple[ConversationMessage, ...],
        trajectory: tuple[TrajectoryStep, ...],
    ) -> TaskEvaluation:
        try:
            return self._evaluator.evaluate(task, messages, trajectory)
        except TaskEvaluatorError:
            raise
        except Exception as error:
            raise TaskEvaluatorError(_EVALUATION_ERROR) from error


def _validate_inputs(
    *,
    bundle: PromptBundle,
    task: TaskDefinition,
    config: ExperimentConfig,
) -> None:
    if not (
        isinstance(bundle, PromptBundle)
        and isinstance(task, TaskDefinition)
        and isinstance(config, ExperimentConfig)
    ):
        raise ExperimentValidationError(_INPUT_TYPE_ERROR)
    if config.task_ids != [task.task_id]:
        raise ExperimentValidationError(_TASK_ERROR)
    if config.environment is not task.environment:
        raise ExperimentValidationError(_ENVIRONMENT_ERROR)
    if config.concurrency != 1:
        raise ExperimentValidationError(_CONCURRENCY_ERROR)
