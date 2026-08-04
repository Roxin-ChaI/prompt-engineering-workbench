"""Core contracts for prompt engineering experiments."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MODEL_CONFIG = ConfigDict(extra="forbid", str_strip_whitespace=True)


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


class MessageRole(StrEnum):
    """Roles used in normalized conversation messages."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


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


class ConversationMessage(BaseModel):
    """Normalized text message in an experiment trajectory."""

    model_config = MODEL_CONFIG

    role: MessageRole
    content: str | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @field_validator("content", "tool_call_id", "name")
    @classmethod
    def validate_optional_text(cls, value: str | None) -> str | None:
        """Reject optional text fields when they contain only whitespace."""
        if value == "":
            raise ValueError("optional text fields must not be blank")
        return value

    @model_validator(mode="after")
    def validate_role_fields(self) -> "ConversationMessage":
        """Enforce content and tool-call fields appropriate to the role."""
        if self.role is MessageRole.TOOL:
            if self.content is None:
                raise ValueError("tool messages require content")
            if self.tool_call_id is None:
                raise ValueError("tool messages require tool_call_id")
        else:
            if self.content is None:
                raise ValueError("non-tool messages require content")
            if self.tool_call_id is not None:
                raise ValueError("non-tool messages cannot include tool_call_id")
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
