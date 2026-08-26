"""Core contracts for prompt engineering experiments."""

from enum import StrEnum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

MODEL_CONFIG = ConfigDict(extra="forbid", str_strip_whitespace=True)
NonBlankCriterion = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class ExperimentVariant(StrEnum):
    """Supported prompt ablation variants."""

    BASELINE = "baseline"
    TONE_TRUMP = "tone_trump"
    TONE_CASUAL = "tone_casual"
    WIKI_RANDOM = "wiki_random"
    NO_TOOL_DESC = "no_tool_desc"
    ALL_ABLATIONS = "all_ablations"


class EnvironmentName(StrEnum):
    """Supported experiment environments."""

    AIRLINE = "airline"
    RETAIL = "retail"


class TaskSuccessCriteria(BaseModel):
    """Immutable, deterministic success conditions for one task."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    require_final_response: bool = True
    exact_response: NonBlankCriterion | None = None
    required_response_substrings: tuple[NonBlankCriterion, ...] = ()
    forbidden_response_substrings: tuple[NonBlankCriterion, ...] = ()
    required_tool_names: tuple[NonBlankCriterion, ...] = ()
    forbidden_tool_names: tuple[NonBlankCriterion, ...] = ()

    @model_validator(mode="after")
    def validate_consistent_criteria(self) -> "TaskSuccessCriteria":
        """Reject empty, duplicate, or deterministically conflicting criteria."""
        sequence_fields = (
            "required_response_substrings",
            "forbidden_response_substrings",
            "required_tool_names",
            "forbidden_tool_names",
        )
        normalized: dict[str, tuple[str, ...]] = {}
        for field_name in sequence_fields:
            values = getattr(self, field_name)
            normalized_values = tuple(value.strip().casefold() for value in values)
            if len(normalized_values) != len(set(normalized_values)):
                raise ValueError(f"{field_name} must not contain duplicates")
            normalized[field_name] = normalized_values

        if set(normalized["required_response_substrings"]) & set(
            normalized["forbidden_response_substrings"]
        ):
            raise ValueError("response substring criteria must not conflict")
        if set(normalized["required_tool_names"]) & set(
            normalized["forbidden_tool_names"]
        ):
            raise ValueError("tool name criteria must not conflict")

        if self.exact_response is not None:
            exact_response = self.exact_response.strip().casefold()
            if any(
                forbidden in exact_response
                for forbidden in normalized["forbidden_response_substrings"]
            ):
                raise ValueError("exact response conflicts with a forbidden substring")

        if (
            not self.require_final_response
            and self.exact_response is None
            and not any(getattr(self, field_name) for field_name in sequence_fields)
        ):
            raise ValueError("at least one success criterion is required")
        return self


class TaskDefinition(BaseModel):
    """Immutable task input for one environment-backed experiment."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    task_id: str = Field(min_length=1)
    environment: EnvironmentName
    instruction: str = Field(min_length=1)
    success_criteria: TaskSuccessCriteria | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class MessageRole(StrEnum):
    """Roles used in normalized conversation messages."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ThinkingMode(StrEnum):
    """Whether DeepSeek thinking mode is enabled."""

    ENABLED = "enabled"
    DISABLED = "disabled"


class ReasoningEffort(StrEnum):
    """Supported reasoning effort levels."""

    HIGH = "high"
    MAX = "max"


class ToolChoice(StrEnum):
    """Supported model tool-selection policies."""

    NONE = "none"
    AUTO = "auto"
    REQUIRED = "required"


class ToolParameter(BaseModel):
    """Declarative description of a tool parameter."""

    model_config = MODEL_CONFIG

    name: str = Field(min_length=1)
    type: str = Field(min_length=1)
    description: str | None = None
    required: bool = False

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        """Reject descriptions that contain only whitespace."""
        if value == "":
            raise ValueError("description must not be blank")
        return value


class ToolDefinition(BaseModel):
    """Serializable tool metadata without executable behavior."""

    model_config = MODEL_CONFIG

    name: str = Field(min_length=1)
    description: str | None
    parameters: list[ToolParameter]

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        """Reject descriptions that contain only whitespace."""
        if value == "":
            raise ValueError("description must not be blank")
        return value

    @model_validator(mode="after")
    def validate_unique_parameter_names(self) -> "ToolDefinition":
        """Require parameter names to be unique while preserving their order."""
        names = [parameter.name for parameter in self.parameters]
        if len(names) != len(set(names)):
            raise ValueError("tool parameter names must be unique")
        return self


class PromptBundle(BaseModel):
    """Immutable prompt materials supplied to an ablation transform."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    system_prompt: str = Field(min_length=1)
    wiki_rules: tuple[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)],
        ...,
    ] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...]

    @model_validator(mode="after")
    def validate_unique_tool_names(self) -> "PromptBundle":
        """Require tool names to be unique without changing their order."""
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("prompt bundle tool names must be unique")
        return self


class ModelToolCall(BaseModel):
    """Provider tool call data preserved for later dispatch."""

    model_config = MODEL_CONFIG

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments_json: Annotated[str, StringConstraints(strip_whitespace=False)]

    @field_validator("arguments_json")
    @classmethod
    def validate_arguments_json(cls, value: str) -> str:
        """Preserve raw arguments while rejecting a blank value."""
        if not value.strip():
            raise ValueError("arguments_json must not be blank")
        return value


class ConversationMessage(BaseModel):
    """Normalized text message in an experiment trajectory."""

    model_config = MODEL_CONFIG

    role: MessageRole
    content: str | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ModelToolCall] = Field(default_factory=list)

    @field_validator("tool_call_id", "name", "reasoning_content")
    @classmethod
    def validate_optional_text(cls, value: str | None) -> str | None:
        """Reject optional text fields when they contain only whitespace."""
        if value == "":
            raise ValueError("optional text fields must not be blank")
        return value

    @model_validator(mode="after")
    def validate_role_fields(self) -> "ConversationMessage":
        """Enforce content and tool-call fields appropriate to the role."""
        if self.role is MessageRole.ASSISTANT:
            if self.tool_call_id is not None:
                raise ValueError("assistant messages cannot include tool_call_id")
            if not (self.content or self.reasoning_content or self.tool_calls):
                raise ValueError("assistant messages require content or tool calls")
            call_ids = [tool_call.call_id for tool_call in self.tool_calls]
            if len(call_ids) != len(set(call_ids)):
                raise ValueError("assistant tool call IDs must be unique")
            return self

        if not self.content:
            raise ValueError("system, user, and tool messages require content")
        if self.role is MessageRole.TOOL:
            if self.tool_call_id is None:
                raise ValueError("tool messages require tool_call_id")
        elif self.tool_call_id is not None:
            raise ValueError("system and user messages cannot include tool_call_id")

        if self.reasoning_content is not None:
            raise ValueError("only assistant messages can include reasoning_content")
        if self.tool_calls:
            raise ValueError("only assistant messages can include tool_calls")
        return self


class AblationSettings(BaseModel):
    """Boolean switches enabled by an experiment variant."""

    model_config = MODEL_CONFIG

    modify_tone: bool = False
    randomize_wiki: bool = False
    remove_tool_descriptions: bool = False

    @classmethod
    def for_variant(cls, variant: ExperimentVariant) -> "AblationSettings":
        """Return the exact ablation switches for a variant."""
        if variant in {
            ExperimentVariant.TONE_TRUMP,
            ExperimentVariant.TONE_CASUAL,
        }:
            return cls(modify_tone=True)
        if variant is ExperimentVariant.WIKI_RANDOM:
            return cls(randomize_wiki=True)
        if variant is ExperimentVariant.NO_TOOL_DESC:
            return cls(remove_tool_descriptions=True)
        if variant is ExperimentVariant.ALL_ABLATIONS:
            return cls(
                modify_tone=True,
                randomize_wiki=True,
                remove_tool_descriptions=True,
            )
        return cls()


class ExperimentConfig(BaseModel):
    """Validated definition of one experiment run."""

    model_config = MODEL_CONFIG

    experiment_id: str = Field(min_length=1)
    variant: ExperimentVariant
    environment: EnvironmentName
    task_ids: list[str] = Field(min_length=1)
    max_steps: int = Field(default=30, gt=0)
    seed: int = Field(default=0, ge=0)
    concurrency: int = Field(default=1, gt=0)

    @field_validator("task_ids")
    @classmethod
    def validate_task_ids(cls, values: list[str]) -> list[str]:
        """Reject blank IDs and deduplicate them without changing order."""
        unique_values: list[str] = []
        seen: set[str] = set()
        for value in values:
            if not value:
                raise ValueError("task IDs must not be blank")
            if value not in seen:
                unique_values.append(value)
                seen.add(value)
        return unique_values

    @property
    def ablations(self) -> AblationSettings:
        """Return ablation switches implied by the selected variant."""
        return AblationSettings.for_variant(self.variant)


class ToolCallRecord(BaseModel):
    """Recorded tool call data without execution behavior."""

    model_config = MODEL_CONFIG

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, object]
    result: str | None = None
    error: str | None = None

    @field_validator("result", "error")
    @classmethod
    def validate_outcome_text(cls, value: str | None) -> str | None:
        """Reject result and error values that contain only whitespace."""
        if value == "":
            raise ValueError("tool call outcomes must not be blank")
        return value

    @model_validator(mode="after")
    def validate_single_outcome(self) -> "ToolCallRecord":
        """Prevent a call from carrying both a result and an error."""
        if self.result is not None and self.error is not None:
            raise ValueError("result and error cannot both be present")
        return self


class TrajectoryStep(BaseModel):
    """One indexed step in an experiment trajectory."""

    model_config = MODEL_CONFIG

    step_index: int = Field(ge=0)
    messages: list[ConversationMessage] = Field(min_length=1)
    tool_calls: list[ToolCallRecord]


class ExperimentResult(BaseModel):
    """Serializable result of one experiment task."""

    model_config = MODEL_CONFIG

    experiment_id: str = Field(min_length=1)
    variant: ExperimentVariant
    environment: EnvironmentName
    task_id: str = Field(min_length=1)
    reward: float = Field(allow_inf_nan=False)
    completed: bool
    steps: list[TrajectoryStep]
    metadata: dict[str, object] = Field(default_factory=dict)


class TaskEvaluation(BaseModel):
    """Immutable externally evaluated outcome for one task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reward: float = Field(allow_inf_nan=False)
    completed: bool
    metadata: dict[str, object] = Field(default_factory=dict)


class ModelRequest(BaseModel):
    """Provider-neutral request for one model completion."""

    model_config = MODEL_CONFIG

    messages: list[ConversationMessage] = Field(min_length=1)
    tools: list[ToolDefinition] = Field(default_factory=list)
    thinking: ThinkingMode = ThinkingMode.ENABLED
    reasoning_effort: ReasoningEffort | None = None
    tool_choice: ToolChoice | None = ToolChoice.AUTO
    max_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_request_options(self) -> "ModelRequest":
        """Require request options to be internally consistent."""
        if self.thinking is ThinkingMode.DISABLED and self.reasoning_effort is not None:
            raise ValueError("disabled thinking cannot include reasoning_effort")
        if not self.tools and self.tool_choice is ToolChoice.REQUIRED:
            raise ValueError("tool_choice required needs at least one tool")
        return self


class TokenUsage(BaseModel):
    """Token counts reported by the model provider."""

    model_config = MODEL_CONFIG

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_total_tokens(self) -> "TokenUsage":
        """Ensure the total is not smaller than either component."""
        if self.total_tokens < max(self.prompt_tokens, self.completion_tokens):
            raise ValueError("total_tokens cannot be smaller than token components")
        return self


class ModelResponse(BaseModel):
    """Provider-neutral response from one model completion."""

    model_config = MODEL_CONFIG

    response_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    message: ConversationMessage
    finish_reason: str | None = None
    usage: TokenUsage | None = None

    @field_validator("finish_reason")
    @classmethod
    def validate_finish_reason(cls, value: str | None) -> str | None:
        """Reject a finish reason that contains only whitespace."""
        if value == "":
            raise ValueError("finish_reason must not be blank")
        return value

    @model_validator(mode="after")
    def validate_assistant_message(self) -> "ModelResponse":
        """Require the response message to use the assistant role."""
        if self.message.role is not MessageRole.ASSISTANT:
            raise ValueError("model responses require an assistant message")
        return self
