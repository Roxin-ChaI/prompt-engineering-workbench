from typing import cast

import pytest
from pydantic import ValidationError

from prompt_engineering_workbench import (
    AblationSettings,
    AgentLoopError,
    AgentStepError,
    ConfigurationError,
    ConversationMessage,
    DeterministicTaskEvaluator,
    EnvironmentName,
    EvaluationContractError,
    ExperimentConfig,
    ExperimentOrchestrationError,
    ExperimentResult,
    ExperimentValidationError,
    ExperimentVariant,
    LocalTaskEnvironmentProvider,
    MessageRole,
    ModelAuthenticationError,
    ModelClient,
    ModelClientError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelRequest,
    ModelResponse,
    ModelResponseError,
    ModelTimeoutError,
    ModelToolCall,
    PromptBundle,
    PromptEngineeringWorkbenchError,
    PromptExperimentRunnerClosedError,
    PromptExperimentRunnerConfig,
    ReasoningEffort,
    TaskDefinition,
    TaskEvaluation,
    TaskEvaluatorError,
    TaskInstructionUserSimulator,
    TaskSuccessCriteria,
    ThinkingMode,
    TokenUsage,
    ToolCallRecord,
    ToolChoice,
    ToolDefinition,
    ToolExecutorError,
    ToolHandler,
    ToolParameter,
    ToolRegistrationError,
    TrajectoryStep,
    create_prompt_experiment_runner,
)


def test_root_exports_complete_public_contract() -> None:
    public_symbols = (
        AblationSettings,
        AgentLoopError,
        AgentStepError,
        ConfigurationError,
        ConversationMessage,
        DeterministicTaskEvaluator,
        EnvironmentName,
        EvaluationContractError,
        ExperimentConfig,
        ExperimentOrchestrationError,
        ExperimentResult,
        ExperimentValidationError,
        ExperimentVariant,
        LocalTaskEnvironmentProvider,
        MessageRole,
        ModelAuthenticationError,
        ModelClient,
        ModelClientError,
        ModelConnectionError,
        ModelRateLimitError,
        ModelRequest,
        ModelResponse,
        ModelResponseError,
        ModelTimeoutError,
        ModelToolCall,
        PromptBundle,
        PromptEngineeringWorkbenchError,
        PromptExperimentRunnerConfig,
        PromptExperimentRunnerClosedError,
        ReasoningEffort,
        TaskDefinition,
        TaskEvaluation,
        TaskEvaluatorError,
        TaskInstructionUserSimulator,
        TaskSuccessCriteria,
        ThinkingMode,
        TokenUsage,
        ToolCallRecord,
        ToolChoice,
        ToolDefinition,
        ToolExecutorError,
        ToolHandler,
        ToolParameter,
        ToolRegistrationError,
        TrajectoryStep,
        create_prompt_experiment_runner,
    )

    assert all(
        symbol.__module__.startswith("prompt_engineering_workbench")
        for symbol in public_symbols
    )


def test_public_experiment_config_validates_inputs() -> None:
    config = ExperimentConfig(
        experiment_id="experiment-1",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        task_ids=["task-1", "task-1", "task-2"],
        max_steps=12,
        seed=7,
        concurrency=1,
    )

    assert config.task_ids == ["task-1", "task-2"]
    assert config.ablations == AblationSettings()


def test_public_task_success_criteria_round_trips() -> None:
    criteria = TaskSuccessCriteria(
        required_response_substrings=("confirmed",),
        required_tool_names=("lookup",),
    )

    assert TaskSuccessCriteria.model_validate(criteria.model_dump()) == criteria


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("experiment_id", ""),
        ("task_ids", []),
        ("max_steps", 0),
        ("seed", -1),
        ("concurrency", 0),
    ],
)
def test_public_experiment_config_rejects_invalid_values(
    field: str,
    value: object,
) -> None:
    values: dict[str, object] = {
        "experiment_id": "experiment-1",
        "variant": ExperimentVariant.BASELINE,
        "environment": EnvironmentName.AIRLINE,
        "task_ids": ["task-1"],
        "max_steps": 12,
        "seed": 7,
        "concurrency": 1,
    }
    values[field] = value

    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(values)


def test_public_experiment_result_round_trips() -> None:
    result = ExperimentResult(
        experiment_id="experiment-1",
        variant=ExperimentVariant.BASELINE,
        environment=EnvironmentName.AIRLINE,
        task_id="task-1",
        reward=1.0,
        completed=True,
        steps=[],
        metadata={"evaluation": {"passed": True}},
    )

    assert ExperimentResult.model_validate(result.model_dump()) == result


def test_public_model_client_is_provider_neutral_runtime_boundary() -> None:
    class StubModelClient:
        def complete(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

    client = cast(object, StubModelClient())

    assert isinstance(client, ModelClient)


def test_public_errors_preserve_categorized_hierarchy() -> None:
    error_types = (
        ConfigurationError,
        ExperimentValidationError,
        ModelClientError,
        ModelResponseError,
        TaskEvaluatorError,
        EvaluationContractError,
        ExperimentOrchestrationError,
        PromptExperimentRunnerClosedError,
    )

    assert all(
        issubclass(error_type, PromptEngineeringWorkbenchError)
        for error_type in error_types
    )
    assert issubclass(ModelResponseError, ModelClientError)
    assert issubclass(EvaluationContractError, TaskEvaluatorError)
