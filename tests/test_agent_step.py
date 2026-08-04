"""Offline tests for one agent decision and message assembly."""

import builtins
import os
import random
import socket
from dataclasses import FrozenInstanceError, fields

import pytest

from prompt_engineering_workbench.agent_step import AgentStepResult, AgentStepRunner
from prompt_engineering_workbench.exceptions import (
    AgentStepError,
    ModelClientError,
    ModelTimeoutError,
    PromptEngineeringWorkbenchError,
    ToolExecutorError,
    ToolRegistrationError,
)
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    MessageRole,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    ReasoningEffort,
    ThinkingMode,
    TokenUsage,
    ToolCallRecord,
    ToolChoice,
    ToolDefinition,
    ToolParameter,
)
from prompt_engineering_workbench.tool_executor import ToolExecutor
from tests.fakes.fake_model_client import FakeModelClient
from tests.fakes.fake_tool_executor import FakeToolExecutor

MISMATCH_ERROR = (
    "Tool executor returned records that do not match the requested tool calls."
)


class RaisingModelClient:
    """ModelClient-shaped test double that raises one configured BaseException."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Record the request and raise the configured exception."""
        self.calls.append(request)
        raise self.error


class RaisingToolExecutor:
    """ToolExecutor-shaped test double that raises one configured BaseException."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls: list[tuple[ModelToolCall, ...]] = []

    def execute(
        self,
        tool_calls: tuple[ModelToolCall, ...],
    ) -> tuple[ToolCallRecord, ...]:
        """Record the tool-call tuple and raise the configured exception."""
        self.calls.append(tool_calls)
        raise self.error


def make_history() -> list[ConversationMessage]:
    """Build an ordered two-message request history."""
    return [
        ConversationMessage(role=MessageRole.SYSTEM, content="Original system."),
        ConversationMessage(role=MessageRole.USER, content="Original user."),
    ]


def make_request(*, with_options: bool = False) -> ModelRequest:
    """Build a valid provider-neutral model request."""
    if not with_options:
        return ModelRequest(messages=make_history())

    tool = ToolDefinition(
        name="lookup",
        description="Keep this tool description.",
        parameters=[
            ToolParameter(
                name="query",
                type="string",
                description="Keep this parameter description.",
                required=True,
            )
        ],
    )
    return ModelRequest(
        messages=make_history(),
        tools=[tool],
        thinking=ThinkingMode.ENABLED,
        reasoning_effort=ReasoningEffort.HIGH,
        tool_choice=ToolChoice.REQUIRED,
        max_tokens=321,
    )


def make_call(
    call_id: str = "call-1",
    tool_name: str = "lookup",
    arguments_json: str = "{}",
) -> ModelToolCall:
    """Build one structured model tool call."""
    return ModelToolCall(
        call_id=call_id,
        tool_name=tool_name,
        arguments_json=arguments_json,
    )


def make_response(
    message: ConversationMessage | None = None,
    *,
    finish_reason: str | None = "stop",
    usage: TokenUsage | None = None,
) -> ModelResponse:
    """Build one provider-neutral model response."""
    if message is None:
        message = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Final answer.",
        )
    return ModelResponse(
        response_id="response-1",
        model="deepseek-v4-flash",
        message=message,
        finish_reason=finish_reason,
        usage=usage,
    )


def make_record(
    call: ModelToolCall,
    *,
    result: str | None = "success",
    error: str | None = None,
) -> ToolCallRecord:
    """Build one record aligned with a model tool call."""
    return ToolCallRecord(
        call_id=call.call_id,
        tool_name=call.tool_name,
        arguments={"kept": True},
        result=result,
        error=error,
    )


def make_result(records: tuple[ToolCallRecord, ...] = ()) -> AgentStepResult:
    """Build a direct AgentStepResult for dataclass contract tests."""
    response = make_response()
    assistant = response.message
    return AgentStepResult(
        model_response=response,
        tool_records=records,
        appended_messages=(assistant,),
        next_messages=(assistant,),
    )


def test_agent_step_result_is_frozen_slotted_and_scope_limited() -> None:
    result = make_result()

    assert not hasattr(result, "__dict__")
    assert set(AgentStepResult.__slots__) == {
        "model_response",
        "tool_records",
        "appended_messages",
        "next_messages",
    }
    assert {field.name for field in fields(AgentStepResult)} == {
        "model_response",
        "tool_records",
        "appended_messages",
        "next_messages",
    }
    assert not hasattr(result, "completed")
    assert not hasattr(result, "reward")
    assert not hasattr(result, "step_index")

    with pytest.raises(FrozenInstanceError):
        result.tool_records = ()


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ((), False),
        ((make_record(make_call()),), True),
        ((make_record(make_call(), result=None, error="failed"),), True),
    ],
)
def test_has_tool_calls_depends_only_on_record_presence(
    records: tuple[ToolCallRecord, ...],
    expected: bool,
) -> None:
    assert make_result(records).has_tool_calls is expected


def test_agent_step_error_extends_application_error() -> None:
    assert issubclass(AgentStepError, PromptEngineeringWorkbenchError)


def test_runner_accepts_protocol_dependencies_without_calling_them() -> None:
    response = make_response()
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([()])
    response_before = response.model_dump()

    AgentStepRunner(model_client, tool_executor)

    assert isinstance(model_client, ModelClient)
    assert isinstance(tool_executor, ToolExecutor)
    assert model_client.requests == []
    assert tool_executor.calls == []
    assert tool_executor.remaining_response_count == 1
    assert response.model_dump() == response_before


def test_runner_construction_does_not_read_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_environment(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"environment access is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_environment)

    AgentStepRunner(FakeModelClient([make_response()]), FakeToolExecutor([()]))


def test_text_response_uses_one_model_call_and_no_tool_execution() -> None:
    request = make_request()
    history = tuple(request.messages)
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="One answer.",
    )
    response = make_response(assistant)
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([])

    result = AgentStepRunner(model_client, tool_executor).run(request)

    assert model_client.requests == [request]
    assert model_client.requests[0] is request
    assert tool_executor.calls == []
    assert result.model_response is response
    assert result.model_response.message is assistant
    assert result.tool_records == ()
    assert result.appended_messages == (assistant,)
    assert result.appended_messages[0] is assistant
    assert result.next_messages == (*history, assistant)
    assert result.next_messages[0] is history[0]
    assert result.next_messages[1] is history[1]
    assert result.next_messages[2] is assistant
    assert result.has_tool_calls is False


@pytest.mark.parametrize(
    "assistant",
    [
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            reasoning_content="Reasoning only.",
        ),
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Visible answer.",
            reasoning_content="Preserved reasoning.",
            name="named-assistant",
        ),
    ],
)
def test_no_tool_response_preserves_assistant_fields(
    assistant: ConversationMessage,
) -> None:
    usage = TokenUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5)
    response = make_response(
        assistant,
        finish_reason="custom-finish",
        usage=usage,
    )
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([])

    result = AgentStepRunner(model_client, tool_executor).run(make_request())

    assert result.model_response is response
    assert result.model_response.message is assistant
    assert result.appended_messages[0] is assistant
    assert result.model_response.message.content == assistant.content
    assert (
        result.model_response.message.reasoning_content == assistant.reasoning_content
    )
    assert result.model_response.message.name == assistant.name
    assert result.model_response.finish_reason == "custom-finish"
    assert result.model_response.usage is usage
    assert tool_executor.calls == []


def test_run_preserves_request_data_containers_and_generation_options() -> None:
    request = make_request(with_options=True)
    before = request.model_dump()
    messages = request.messages
    tools = request.tools
    first_message = messages[0]
    first_tool = tools[0]
    response = make_response()
    model_client = FakeModelClient([response])

    AgentStepRunner(model_client, FakeToolExecutor([])).run(request)

    assert model_client.requests[0] is request
    assert request.model_dump() == before
    assert request.messages is messages
    assert request.tools is tools
    assert request.messages[0] is first_message
    assert request.tools[0] is first_tool
    assert request.thinking is ThinkingMode.ENABLED
    assert request.reasoning_effort is ReasoningEffort.HIGH
    assert request.tool_choice is ToolChoice.REQUIRED
    assert request.max_tokens == 321


def test_single_successful_tool_call_preserves_identity_and_builds_tool_message() -> (
    None
):
    call = make_call(arguments_json='{"query":"hello"}')
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content="Need a lookup.",
        tool_calls=[call],
    )
    response = make_response(assistant, finish_reason="tool_calls")
    record = make_record(call, result='{"found":true}')
    records = (record,)
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([records])
    request = make_request()
    history = tuple(request.messages)

    result = AgentStepRunner(model_client, tool_executor).run(request)

    assert len(model_client.requests) == 1
    assert model_client.requests[0] is request
    assert len(tool_executor.calls) == 1
    assert isinstance(tool_executor.calls[0], tuple)
    assert tool_executor.calls[0][0] is assistant.tool_calls[0]
    assert tool_executor.calls[0][0] is call
    assert result.model_response is response
    assert result.tool_records is records
    assert result.tool_records[0] is record
    assert result.appended_messages[0] is assistant
    assert len(result.appended_messages) == 2
    tool_message = result.appended_messages[1]
    assert tool_message.role is MessageRole.TOOL
    assert tool_message.content == '{"found":true}'
    assert tool_message.tool_call_id == "call-1"
    assert tool_message.name == "lookup"
    assert tool_message.reasoning_content is None
    assert tool_message.tool_calls == []
    assert "arguments" not in tool_message.model_dump()
    assert result.next_messages == (*history, assistant, tool_message)
    assert result.has_tool_calls is True


def test_failed_tool_record_becomes_unmodified_tool_message_content() -> None:
    call = make_call(arguments_json='{"secret":"not-in-message"}')
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=[call],
    )
    response = make_response(assistant)
    error_text = "Tool execution failed: ValueError."
    record = make_record(call, result=None, error=error_text)
    records = (record,)

    result = AgentStepRunner(
        FakeModelClient([response]),
        FakeToolExecutor([records]),
    ).run(make_request())

    tool_message = result.appended_messages[1]
    assert result.tool_records is records
    assert result.has_tool_calls is True
    assert tool_message.content == error_text
    assert tool_message.content == record.error
    assert not tool_message.content.startswith("Error:")
    assert "not-in-message" not in tool_message.content
    assert "arguments" not in tool_message.model_dump()
    assert result.next_messages[-1] is tool_message


def test_multiple_mixed_tool_calls_preserve_all_order_and_objects() -> None:
    first_call = make_call("call-1", "lookup", '{"query":"first"}')
    second_call = make_call("call-2", "notify", '{"message":"second"}')
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="I will use both tools.",
        reasoning_content="Preserve this reasoning.",
        name="agent-name",
        tool_calls=[first_call, second_call],
    )
    tool_calls_list = assistant.tool_calls
    response = make_response(assistant, finish_reason="tool_calls")
    first_record = make_record(first_call, result="lookup result")
    second_record = make_record(
        second_call,
        result=None,
        error="Tool execution failed: RuntimeError.",
    )
    records = (first_record, second_record)
    records_before = tuple(record.model_dump() for record in records)
    request = make_request()
    history = tuple(request.messages)
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([records])

    result = AgentStepRunner(model_client, tool_executor).run(request)

    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1
    assert tool_executor.calls[0] == (first_call, second_call)
    assert tool_executor.calls[0][0] is first_call
    assert tool_executor.calls[0][1] is second_call
    assert result.model_response is response
    assert result.model_response.message is assistant
    assert assistant.tool_calls is tool_calls_list
    assert assistant.tool_calls == [first_call, second_call]
    assert result.tool_records is records
    assert result.tool_records[0] is first_record
    assert result.tool_records[1] is second_record
    assert tuple(record.model_dump() for record in records) == records_before
    assert result.appended_messages[0] is assistant
    assert [message.content for message in result.appended_messages[1:]] == [
        "lookup result",
        "Tool execution failed: RuntimeError.",
    ]
    assert [message.tool_call_id for message in result.appended_messages[1:]] == [
        "call-1",
        "call-2",
    ]
    assert [message.name for message in result.appended_messages[1:]] == [
        "lookup",
        "notify",
    ]
    assert all(
        message is not history_message
        for message in result.appended_messages
        for history_message in history
    )
    assert result.next_messages[: len(history)] == history
    assert result.next_messages[len(history) :] == result.appended_messages
    assert result.next_messages[0] is history[0]
    assert result.next_messages[1] is history[1]
    assert result.appended_messages.count(assistant) == 1
    assert assistant.content == "I will use both tools."
    assert assistant.reasoning_content == "Preserve this reasoning."
    assert assistant.name == "agent-name"


@pytest.mark.parametrize(
    "case",
    ["missing", "extra", "call_id", "tool_name", "reversed"],
)
def test_mismatched_tool_records_raise_stable_redacted_error(case: str) -> None:
    first_call = make_call("call-1", "lookup", '{"secret":"first-secret"}')
    second_call = make_call("call-2", "notify", '{"secret":"second-secret"}')
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="private assistant content",
        tool_calls=[first_call, second_call],
    )
    response = make_response(assistant)
    first_record = make_record(first_call, result="private result")
    second_record = make_record(
        second_call,
        result=None,
        error="private error",
    )

    if case == "missing":
        records = (first_record,)
    elif case == "extra":
        records = (
            first_record,
            second_record,
            make_record(make_call("call-3", "other")),
        )
    elif case == "call_id":
        records = (
            make_record(make_call("wrong-id", "lookup")),
            second_record,
        )
    elif case == "tool_name":
        records = (
            make_record(make_call("call-1", "wrong-tool")),
            second_record,
        )
    else:
        records = (second_record, first_record)

    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([records])

    with pytest.raises(AgentStepError) as captured:
        AgentStepRunner(model_client, tool_executor).run(make_request())

    assert str(captured.value) == MISMATCH_ERROR
    assert "first-secret" not in str(captured.value)
    assert "second-secret" not in str(captured.value)
    assert "private assistant content" not in str(captured.value)
    assert "private result" not in str(captured.value)
    assert "private error" not in str(captured.value)
    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1
    assert tool_executor.calls[0][0] is first_call
    assert tool_executor.calls[0][1] is second_call
    assert tool_executor.remaining_response_count == 0


def test_record_without_result_or_error_raises_safe_error() -> None:
    call = make_call(arguments_json='{"secret":"hidden"}')
    response = make_response(
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call])
    )
    record = make_record(call, result=None, error=None)
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([(record,)])

    with pytest.raises(AgentStepError) as captured:
        AgentStepRunner(model_client, tool_executor).run(make_request())

    assert str(captured.value) == (
        "Tool executor returned a record without a result or error."
    )
    assert "hidden" not in str(captured.value)
    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1


@pytest.mark.parametrize("error_type", [ModelClientError, ModelTimeoutError])
def test_model_errors_and_exception_chains_propagate_unchanged(
    error_type: type[ModelClientError],
) -> None:
    cause = RuntimeError("provider cause")
    error = error_type("model failure")
    error.__cause__ = cause
    model_client = FakeModelClient([make_response()], error=error)
    tool_executor = FakeToolExecutor([()])

    with pytest.raises(error_type) as captured:
        AgentStepRunner(model_client, tool_executor).run(make_request())

    assert captured.value is error
    assert captured.value.__cause__ is cause
    assert len(model_client.requests) == 1
    assert tool_executor.calls == []
    assert tool_executor.remaining_response_count == 1


@pytest.mark.parametrize("error_type", [ToolExecutorError, ToolRegistrationError])
def test_tool_errors_and_exception_chains_propagate_unchanged(
    error_type: type[ToolExecutorError],
) -> None:
    call = make_call()
    response = make_response(
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call])
    )
    cause = RuntimeError("executor cause")
    error = error_type("tool failure")
    error.__cause__ = cause
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([()], error=error)

    with pytest.raises(error_type) as captured:
        AgentStepRunner(model_client, tool_executor).run(make_request())

    assert captured.value is error
    assert captured.value.__cause__ is cause
    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1
    assert tool_executor.calls[0][0] is call
    assert tool_executor.remaining_response_count == 1


def test_fake_tool_executor_assertion_error_is_not_wrapped() -> None:
    call = make_call()
    response = make_response(
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call])
    )
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([])

    with pytest.raises(AssertionError, match="no responses remaining"):
        AgentStepRunner(model_client, tool_executor).run(make_request())

    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("stage", ["model", "tool"])
def test_process_control_exceptions_propagate_unchanged(
    error_type: type[BaseException],
    stage: str,
) -> None:
    error = error_type("stop")
    call = make_call()
    response = make_response(
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call])
    )

    if stage == "model":
        model_client = RaisingModelClient(error)
        tool_executor = RaisingToolExecutor(AssertionError("must not run"))
    else:
        model_client = FakeModelClient([response])
        tool_executor = RaisingToolExecutor(error)

    with pytest.raises(error_type) as captured:
        AgentStepRunner(model_client, tool_executor).run(make_request())

    assert captured.value is error
    if stage == "model":
        assert len(model_client.calls) == 1
        assert tool_executor.calls == []
    else:
        assert len(model_client.requests) == 1
        assert len(tool_executor.calls) == 1
        assert tool_executor.calls[0][0] is call


def test_message_boundary_preserves_history_and_does_not_add_policy() -> None:
    request = make_request(with_options=True)
    request.messages[0].content = "A custom system boundary."
    request_before = request.model_dump()
    original_messages = tuple(request.messages)
    original_tools = tuple(request.tools)
    call = make_call()
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="Calling the configured tool.",
        tool_calls=[call],
    )
    record = make_record(call, result="boundary result")

    result = AgentStepRunner(
        FakeModelClient([make_response(assistant)]),
        FakeToolExecutor([(record,)]),
    ).run(request)

    assert request.model_dump() == request_before
    assert result.next_messages[: len(original_messages)] == original_messages
    assert result.next_messages[0] is original_messages[0]
    assert result.next_messages[1] is original_messages[1]
    assert request.tools[0] is original_tools[0]
    assert request.tools[0].description == "Keep this tool description."
    assert request.tools[0].parameters[0].description == (
        "Keep this parameter description."
    )
    assert [message.role for message in result.next_messages] == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
    ]
    assert all(not hasattr(message, "tools") for message in result.next_messages)
    assert all("tone" not in message.model_dump() for message in result.next_messages)
    assert result.appended_messages == (
        assistant,
        result.next_messages[-1],
    )


def test_configured_fake_outcomes_are_consumed_without_mutation() -> None:
    call = make_call()
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=[call],
    )
    response = make_response(assistant)
    record = make_record(call, result="kept result")
    response_before = response.model_dump()
    record_before = record.model_dump()
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([(record,)])

    result = AgentStepRunner(model_client, tool_executor).run(make_request())

    assert result.model_response is response
    assert result.tool_records[0] is record
    assert response.model_dump() == response_before
    assert record.model_dump() == record_before
    assert model_client.requests
    assert tool_executor.remaining_response_count == 0


def test_run_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    response = make_response()
    result = AgentStepRunner(
        FakeModelClient([response]),
        FakeToolExecutor([]),
    ).run(make_request())

    assert result.model_response is response


def test_run_does_not_modify_global_random_state() -> None:
    state_before = random.getstate()

    AgentStepRunner(
        FakeModelClient([make_response()]),
        FakeToolExecutor([]),
    ).run(make_request())

    assert random.getstate() == state_before
