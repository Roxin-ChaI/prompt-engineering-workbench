"""Application exception types."""


class PromptEngineeringWorkbenchError(Exception):
    """Base exception for the application."""


class ConfigurationError(PromptEngineeringWorkbenchError):
    """Raised when application configuration is missing or invalid."""


class ExperimentValidationError(PromptEngineeringWorkbenchError):
    """Raised when an experiment definition violates application rules."""


class ModelClientError(PromptEngineeringWorkbenchError):
    """Base exception for model client failures."""


class ModelAuthenticationError(ModelClientError):
    """Raised when model authentication fails."""


class ModelRateLimitError(ModelClientError):
    """Raised when the model provider rejects a request due to rate limits."""


class ModelTimeoutError(ModelClientError):
    """Raised when a model request times out."""


class ModelConnectionError(ModelClientError):
    """Raised when the model provider cannot be reached."""


class ModelResponseError(ModelClientError):
    """Raised when the provider returns an unusable response."""


class ToolExecutorError(PromptEngineeringWorkbenchError):
    """Base exception for tool executor failures."""


class ToolRegistrationError(ToolExecutorError):
    """Raised when a local tool handler registration is invalid."""


class AgentStepError(PromptEngineeringWorkbenchError):
    """Raised when a single agent step cannot be assembled safely."""


class AgentLoopError(PromptEngineeringWorkbenchError):
    """Raised when a multi-step agent run is configured invalidly."""


class ExperimentOrchestrationError(PromptEngineeringWorkbenchError):
    """Raised when single-task experiment boundaries are inconsistent."""


class PromptExperimentRunnerClosedError(PromptEngineeringWorkbenchError):
    """Raised when a closed public prompt experiment runner is used."""


class TaskEvaluatorError(PromptEngineeringWorkbenchError):
    """Base exception for task evaluation failures."""


class EvaluationContractError(TaskEvaluatorError):
    """Raised when evaluation boundaries return inconsistent data."""


class ResultPersistenceError(PromptEngineeringWorkbenchError):
    """Base exception for experiment result persistence failures."""


class ResultSerializationError(ResultPersistenceError):
    """Raised when an experiment result cannot be serialized safely."""


class ResultArtifactConflictError(ResultPersistenceError):
    """Raised when experiment artifacts already exist."""


class ResultWriteError(ResultPersistenceError):
    """Raised when experiment artifacts cannot be written."""


class BatchExperimentError(PromptEngineeringWorkbenchError):
    """Base exception for batch experiment failures."""


class BatchConfigurationError(BatchExperimentError):
    """Raised when batch tasks do not match the experiment configuration."""


class BatchResultContractError(BatchExperimentError):
    """Raised when a per-task result does not match its requested task."""


class BatchAnalysisError(BatchExperimentError):
    """Raised when batch summary statistics cannot be computed safely."""


class ResultReadError(PromptEngineeringWorkbenchError):
    """Base exception for reading persisted experiment results."""


class ResultArtifactNotFoundError(ResultReadError):
    """Raised when a requested experiment result file is unavailable."""


class ResultDeserializationError(ResultReadError):
    """Raised when a result file cannot be validated as ExperimentResult."""


class ReportError(PromptEngineeringWorkbenchError):
    """Base exception for readable report generation failures."""


class ReportRenderingError(ReportError):
    """Raised when report inputs are inconsistent."""


class ReportArtifactConflictError(ReportError):
    """Raised when the report output path already exists."""


class ReportWriteError(ReportError):
    """Raised when a report cannot be written."""


class DeepSeekE2EError(PromptEngineeringWorkbenchError):
    """Raised when controlled live DeepSeek verification fails."""
