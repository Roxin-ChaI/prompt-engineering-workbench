"""Single-step model decision, tool execution, and message assembly."""

from dataclasses import dataclass

from prompt_engineering_workbench.exceptions import AgentStepError
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    MessageRole,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    ToolCallRecord,
)
from prompt_engineering_workbench.tool_executor import ToolExecutor

_RECORD_MISMATCH_ERROR = (
    "Tool executor returned records that do not match the requested tool calls."
)
_MISSING_OUTCOME_ERROR = "Tool executor returned a record without a result or error."


@dataclass(frozen=True, slots=True)
class AgentStepResult:
    """Outputs assembled by one model decision and optional tool execution."""

    model_response: ModelResponse
    tool_records: tuple[ToolCallRecord, ...]
    appended_messages: tuple[ConversationMessage, ...]
    next_messages: tuple[ConversationMessage, ...]

    @property
    def has_tool_calls(self) -> bool:
        """Return whether this step executed any model-requested tool calls."""
        return bool(self.tool_records)


class AgentStepRunner:
    """Run exactly one model decision and optional batch tool execution."""

    def __init__(
        self,
        model_client: ModelClient,
        tool_executor: ToolExecutor,
    ) -> None:
        self._model_client = model_client
        self._tool_executor = tool_executor

    def run(self, request: ModelRequest) -> AgentStepResult:
        """Execute one model decision and assemble messages for a later step."""
        model_response = self._model_client.complete(request)
        assistant_message = model_response.message
        tool_calls = tuple(assistant_message.tool_calls)

        if not tool_calls:
            appended_messages = (assistant_message,)
            return AgentStepResult(
                model_response=model_response,
                tool_records=(),
                appended_messages=appended_messages,
                next_messages=tuple(request.messages) + appended_messages,
            )

        tool_records = self._tool_executor.execute(tool_calls)
        _validate_tool_records(tool_calls, tool_records)
        tool_messages = tuple(
            _tool_message_from_record(record) for record in tool_records
        )
        appended_messages = (assistant_message, *tool_messages)
        return AgentStepResult(
            model_response=model_response,
            tool_records=tool_records,
            appended_messages=appended_messages,
            next_messages=tuple(request.messages) + appended_messages,
        )


def _validate_tool_records(
    tool_calls: tuple[ModelToolCall, ...],
    tool_records: tuple[ToolCallRecord, ...],
) -> None:
    """Require tool records to correspond positionally to model tool calls."""
    if len(tool_records) != len(tool_calls):
        raise AgentStepError(_RECORD_MISMATCH_ERROR)

    for tool_call, record in zip(tool_calls, tool_records, strict=True):
        if (
            record.call_id != tool_call.call_id
            or record.tool_name != tool_call.tool_name
        ):
            raise AgentStepError(_RECORD_MISMATCH_ERROR)


def _tool_message_from_record(record: ToolCallRecord) -> ConversationMessage:
    """Convert one validated execution record into a tool-role message."""
    if record.result is not None:
        content = record.result
    elif record.error is not None:
        content = record.error
    else:
        raise AgentStepError(_MISSING_OUTCOME_ERROR)

    return ConversationMessage(
        role=MessageRole.TOOL,
        content=content,
        tool_call_id=record.call_id,
        name=record.tool_name,
    )
