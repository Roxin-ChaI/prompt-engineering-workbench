"""Offline tests for bounded multi-step agent execution."""

import builtins
import os
import random
import socket
from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from prompt_engineering_workbench.agent_loop import (
    AgentLoopResult,
    AgentLoopRunner,
    AgentTerminationReason,
)
from prompt_engineering_workbench.agent_step import AgentStepResult, AgentStepRunner
from prompt_engineering_workbench.exceptions import (
    AgentLoopError,
    AgentStepError,
    ModelAuthenticationError,
    ModelClientError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    PromptEngineeringWorkbenchError,
    ToolExecutorError,
    ToolRegistrationError,
)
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
    TrajectoryStep,
)
from tests.fakes.fake_model_client import FakeModelClient
from tests.fakes.fake_tool_executor import FakeToolExecutor

INVALID_MAX_STEPS_ERROR = "max_steps must be a positive integer."


class RecordingStepRunner:
    """Minimal step runner that records requests and returns scripted outcomes."""

    def __init__(
        self,
        outcomes: list[AgentStepResult | BaseException],
    ) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[ModelRequest] = []

    def run(self, request: ModelRequest) -> AgentStepResult:
        """Record a request and return or raise the next outcome."""
        self.requests.append(request)
        if not self._outcomes:
            raise AssertionError("RecordingStepRunner has no outcomes remaining.")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make_history() -> list[ConversationMessage]:
    """Build stable system and user history."""
    return [
        ConversationMessage(role=MessageRole.SYSTEM, content="Original system."),
        ConversationMessage(role=MessageRole.USER, content="Original user."),
    ]


def make_request(*, with_options: bool = True) -> ModelRequest:
    """Build a valid request with optional generation and tool settings."""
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
        reasoning_effort=ReasoningEffort.MAX,
        tool_choice=ToolChoice.REQUIRED,
        max_tokens=654,
    )


def make_call(
    call_id: str = "call-1",
    *,
    arguments_json: str = "{}",
) -> ModelToolCall:
    """Build one lookup tool call."""
    return ModelToolCall(
        call_id=call_id,
        tool_name="lookup",
        arguments_json=arguments_json,
    )


def make_response(
    response_id: str,
    message: ConversationMessage | None = None,
    *,
    finish_reason: str | None = "stop",
) -> ModelResponse:
    """Build one provider-neutral response."""
    if message is None:
        message = ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=f"Final response {response_id}.",
        )
    return ModelResponse(
        response_id=response_id,
        model="deepseek-v4-flash",
        message=message,
        finish_reason=finish_reason,
    )


def make_record(
    call: ModelToolCall,
    *,
    result: str | None = "tool result",
    error: str | None = None,
) -> ToolCallRecord:
    """Build a record aligned with a tool call."""
    return ToolCallRecord(
        call_id=call.call_id,
        tool_name=call.tool_name,
        arguments={"kept": True},
        result=result,
        error=error,
    )


def make_direct_step(
    response_id: str = "response-1",
    *,
    with_tool: bool = False,
    history: tuple[ConversationMessage, ...] = (),
) -> AgentStepResult:
    """Build a direct step result for loop contract tests."""
    if not with_tool:
        response = make_response(response_id)
        assistant = response.message
        return AgentStepResult(
            model_response=response,
            tool_records=(),
            appended_messages=(assistant,),
            next_messages=(*history, assistant),
        )

    call = make_call(f"{response_id}-call")
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content=f"Reasoning for {response_id}.",
        tool_calls=[call],
    )
    response = make_response(response_id, assistant, finish_reason="tool_calls")
    record = make_record(call, result=f"Result for {response_id}.")
    tool_message = ConversationMessage(
        role=MessageRole.TOOL,
        content=record.result,
        tool_call_id=record.call_id,
        name=record.tool_name,
    )
    return AgentStepResult(
        model_response=response,
        tool_records=(record,),
        appended_messages=(assistant, tool_message),
        next_messages=(*history, assistant, tool_message),
    )


def make_trajectory(step: AgentStepResult, index: int = 0) -> TrajectoryStep:
    """Build the trajectory representation of one direct step."""
    return TrajectoryStep(
        step_index=index,
        messages=list(step.appended_messages),
        tool_calls=list(step.tool_records),
    )


def test_termination_reason_values_and_members_are_exact() -> None:
    assert [reason.value for reason in AgentTerminationReason] == [
        "final_response",
        "max_steps",
    ]
    assert set(AgentTerminationReason) == {
        AgentTerminationReason.FINAL_RESPONSE,
        AgentTerminationReason.MAX_STEPS,
    }


@pytest.mark.parametrize(
    ("reason", "expected_completed"),
    [
        (AgentTerminationReason.FINAL_RESPONSE, True),
        (AgentTerminationReason.MAX_STEPS, False),
    ],
)
def test_loop_result_contract_and_properties(
    reason: AgentTerminationReason,
    expected_completed: bool,
) -> None:
    first = make_direct_step("response-1", with_tool=True)
    second = make_direct_step(
        "response-2",
        history=first.next_messages,
    )
    result = AgentLoopResult(
        steps=(first, second),
        trajectory=(make_trajectory(first), make_trajectory(second, 1)),
        final_messages=second.next_messages,
        termination_reason=reason,
    )

    assert not hasattr(result, "__dict__")
    assert set(AgentLoopResult.__slots__) == {
        "steps",
        "trajectory",
        "final_messages",
        "termination_reason",
    }
    assert {field.name for field in fields(AgentLoopResult)} == {
        "steps",
        "trajectory",
        "final_messages",
        "termination_reason",
    }
    assert result.completed is expected_completed
    assert result.step_count == 2
    assert result.final_model_response is second.model_response
    assert result.final_messages is second.next_messages
    assert not hasattr(result, "reward")
    assert not hasattr(result, "task_id")
    assert not hasattr(result, "experiment_id")

    with pytest.raises(FrozenInstanceError):
        result.steps = ()


def test_loop_result_rejects_empty_steps() -> None:
    with pytest.raises(ValueError, match="steps must not be empty"):
        AgentLoopResult(
            steps=(),
            trajectory=(),
            final_messages=(),
            termination_reason=AgentTerminationReason.MAX_STEPS,
        )


def test_loop_result_rejects_trajectory_length_mismatch() -> None:
    step = make_direct_step()

    with pytest.raises(ValueError, match="trajectory length must match steps"):
        AgentLoopResult(
            steps=(step,),
            trajectory=(),
            final_messages=step.next_messages,
            termination_reason=AgentTerminationReason.FINAL_RESPONSE,
        )


def test_agent_loop_error_extends_application_error() -> None:
    assert issubclass(AgentLoopError, PromptEngineeringWorkbenchError)


def test_runner_preserves_injected_step_runner_without_calling_it() -> None:
    step = make_direct_step()
    step_runner = RecordingStepRunner([step])

    runner = AgentLoopRunner(cast(AgentStepRunner, step_runner))

    assert runner._step_runner is step_runner
    assert step_runner.requests == []


def test_runner_construction_does_not_read_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"environment access is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", forbidden)

    AgentLoopRunner(cast(AgentStepRunner, RecordingStepRunner([make_direct_step()])))


@pytest.mark.parametrize(
    "invalid_max_steps",
    [0, -1, -100, True, False, 1.5, "2", None],
)
def test_invalid_max_steps_is_rejected_before_any_step(
    invalid_max_steps: object,
) -> None:
    sensitive_content = "SENSITIVE-REQUEST-CONTENT"
    request = ModelRequest(
        messages=[
            ConversationMessage(
                role=MessageRole.USER,
                content=sensitive_content,
            )
        ]
    )
    before = request.model_dump()
    step_runner = RecordingStepRunner([make_direct_step()])

    with pytest.raises(AgentLoopError) as captured:
        AgentLoopRunner(cast(AgentStepRunner, step_runner)).run(
            request,
            max_steps=cast(int, invalid_max_steps),
        )

    assert str(captured.value) == INVALID_MAX_STEPS_ERROR
    assert sensitive_content not in str(captured.value)
    assert step_runner.requests == []
    assert request.model_dump() == before


@pytest.mark.parametrize("max_steps", [1, 2, 30])
def test_positive_max_steps_accepts_direct_final_response(max_steps: int) -> None:
    step_runner = RecordingStepRunner([make_direct_step()])

    result = AgentLoopRunner(cast(AgentStepRunner, step_runner)).run(
        make_request(),
        max_steps=max_steps,
    )

    assert result.completed is True
    assert result.step_count == 1
    assert len(step_runner.requests) == 1


def test_first_step_final_response_preserves_request_and_response() -> None:
    request = make_request()
    request_before = request.model_dump()
    original_messages = request.messages
    original_tools = request.tools
    history = tuple(request.messages)
    usage = TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6)
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content="Reasoning-only final response.",
        name="final-agent",
    )
    response = ModelResponse(
        response_id="response-final",
        model="deepseek-v4-flash",
        message=assistant,
        finish_reason="arbitrary-finish",
        usage=usage,
    )
    response_before = response.model_dump()
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([])
    step_runner = AgentStepRunner(model_client, tool_executor)

    result = AgentLoopRunner(step_runner).run(request, max_steps=5)

    assert len(model_client.requests) == 1
    assert model_client.requests[0] is request
    assert tool_executor.calls == []
    assert request.model_dump() == request_before
    assert request.messages is original_messages
    assert request.tools is original_tools
    assert result.termination_reason is AgentTerminationReason.FINAL_RESPONSE
    assert result.completed is True
    assert result.step_count == 1
    assert result.steps[0].model_response is response
    assert result.final_model_response is response
    assert result.final_model_response.usage is usage
    assert response.model_dump() == response_before
    assert result.steps[0].appended_messages == (assistant,)
    assert result.final_messages == (*history, assistant)
    assert result.final_messages is result.steps[0].next_messages
    assert len(result.trajectory) == 1
    assert result.trajectory[0].step_index == 0
    assert result.trajectory[0].messages == [assistant]
    assert result.trajectory[0].messages[0] is assistant
    assert result.trajectory[0].tool_calls == []


def test_one_tool_step_then_final_response_preserves_request_options() -> None:
    request = make_request()
    request_before = request.model_dump()
    original_messages = tuple(request.messages)
    original_tools = tuple(request.tools)
    call = make_call(arguments_json='{"query":"first"}')
    first_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="Calling lookup.",
        reasoning_content="Need the tool.",
        name="tool-agent",
        tool_calls=[call],
    )
    tool_calls_list = first_assistant.tool_calls
    first_response = make_response(
        "response-1",
        first_assistant,
        finish_reason="tool_calls",
    )
    final_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="Final answer.",
        reasoning_content="Done reasoning.",
    )
    final_response = make_response("response-2", final_assistant)
    record = make_record(call, result="lookup result")
    records = (record,)
    model_client = FakeModelClient([first_response, final_response])
    tool_executor = FakeToolExecutor([records])

    result = AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
        request, max_steps=4
    )

    assert len(model_client.requests) == 2
    assert model_client.requests[0] is request
    second_request = model_client.requests[1]
    assert second_request is not request
    assert request.model_dump() == request_before
    assert len(tool_executor.calls) == 1
    assert tool_executor.calls[0][0] is call
    assert result.step_count == 2
    assert result.steps[0].model_response is first_response
    assert result.steps[1].model_response is final_response
    assert result.steps[0].tool_records is records
    assert result.steps[0].tool_records[0] is record
    assert first_assistant.tool_calls is tool_calls_list
    assert second_request.messages == list(result.steps[0].next_messages)
    assert second_request.messages is not request.messages
    assert all(
        actual is expected
        for actual, expected in zip(
            second_request.messages,
            result.steps[0].next_messages,
            strict=True,
        )
    )
    assert second_request.messages[0] is original_messages[0]
    assert second_request.messages[1] is original_messages[1]
    assert second_request.messages[-2] is first_assistant
    assert second_request.messages[-1] is result.steps[0].appended_messages[-1]
    assert second_request.tools == request.tools
    assert second_request.tools[0] is original_tools[0]
    assert second_request.thinking is request.thinking
    assert second_request.reasoning_effort is request.reasoning_effort
    assert second_request.tool_choice is request.tool_choice
    assert second_request.max_tokens == request.max_tokens
    assert [step.step_index for step in result.trajectory] == [0, 1]
    assert result.trajectory[0].messages == list(result.steps[0].appended_messages)
    assert result.trajectory[0].messages[0] is first_assistant
    assert result.trajectory[0].messages[1] is second_request.messages[-1]
    assert result.trajectory[0].tool_calls[0] is record
    assert result.trajectory[1].messages == [final_assistant]
    assert result.trajectory[1].tool_calls == []
    assert result.final_messages is result.steps[1].next_messages
    assert result.final_model_response is final_response
    assert result.completed is True


def test_multiple_tool_rounds_accumulate_messages_and_keep_error_feedback() -> None:
    request = make_request()
    first_call = make_call("call-1")
    second_call = make_call("call-2")
    first_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content="First reasoning.",
        tool_calls=[first_call],
    )
    second_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="Trying another tool call.",
        reasoning_content="Second reasoning.",
        tool_calls=[second_call],
    )
    final_assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        reasoning_content="Final reasoning only.",
    )
    responses = [
        make_response("response-1", first_assistant, finish_reason="tool_calls"),
        make_response("response-2", second_assistant, finish_reason="anything"),
        make_response("response-3", final_assistant, finish_reason="tool_calls"),
    ]
    error_record = make_record(
        first_call,
        result=None,
        error="Tool execution failed: ValueError.",
    )
    success_record = make_record(second_call, result="second result")
    error_records = (error_record,)
    success_records = (success_record,)
    model_client = FakeModelClient(responses)
    tool_executor = FakeToolExecutor([error_records, success_records])

    result = AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
        request, max_steps=5
    )

    assert len(model_client.requests) == 3
    assert len(tool_executor.calls) == 2
    assert result.step_count == 3
    assert result.completed is True
    assert result.termination_reason is AgentTerminationReason.FINAL_RESPONSE
    assert [step.step_index for step in result.trajectory] == [0, 1, 2]
    assert model_client.requests[1].messages == list(result.steps[0].next_messages)
    assert model_client.requests[2].messages == list(result.steps[1].next_messages)
    assert model_client.requests[1].messages[-2] is first_assistant
    first_tool_message = model_client.requests[1].messages[-1]
    assert first_tool_message.content == error_record.error
    assert model_client.requests[2].messages[-4] is first_assistant
    assert model_client.requests[2].messages[-3] is first_tool_message
    assert model_client.requests[2].messages[-2] is second_assistant
    assert model_client.requests[2].messages[-1].content == "second result"
    assert first_assistant.reasoning_content == "First reasoning."
    assert first_assistant.tool_calls[0] is first_call
    assert second_assistant.reasoning_content == "Second reasoning."
    assert second_assistant.tool_calls[0] is second_call
    assert result.steps[0].tool_records is error_records
    assert result.steps[1].tool_records is success_records
    assert result.trajectory[0].tool_calls[0] is error_record
    assert result.trajectory[1].tool_calls[0] is success_record
    assert result.trajectory[2].tool_calls == []
    assert result.trajectory[0].messages == list(result.steps[0].appended_messages)
    assert len(result.trajectory[0].messages) == 2
    assert len(result.trajectory[1].messages) == 2
    assert len(result.trajectory[2].messages) == 1


def test_max_steps_one_stops_after_real_tool_step_without_extra_messages() -> None:
    request = make_request()
    call = make_call()
    assistant = ConversationMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=[call],
    )
    response = make_response("response-1", assistant, finish_reason="tool_calls")
    unused_response = make_response("response-unused")
    record = make_record(call)
    model_client = FakeModelClient([response, unused_response])
    tool_executor = FakeToolExecutor([(record,)])

    result = AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
        request, max_steps=1
    )

    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1
    assert result.termination_reason is AgentTerminationReason.MAX_STEPS
    assert result.completed is False
    assert result.step_count == 1
    assert result.final_model_response is response
    assert result.final_messages is result.steps[0].next_messages
    assert result.final_messages[-2] is assistant
    assert result.final_messages[-1].content == record.result
    assert [message.role for message in result.final_messages] == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.TOOL,
    ]
    assert all(
        message.role not in {MessageRole.SYSTEM, MessageRole.USER}
        for message in result.steps[0].appended_messages
    )


def test_max_steps_two_never_calls_a_third_tool_step() -> None:
    request = make_request()
    first_call = make_call("call-1")
    second_call = make_call("call-2")
    first_response = make_response(
        "response-1",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[first_call],
        ),
    )
    second_response = make_response(
        "response-2",
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[second_call],
        ),
    )
    unused_response = make_response("response-unused")
    model_client = FakeModelClient([first_response, second_response, unused_response])
    tool_executor = FakeToolExecutor(
        [
            (make_record(first_call),),
            (make_record(second_call),),
            (),
        ]
    )

    result = AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
        request, max_steps=2
    )

    assert len(model_client.requests) == 2
    assert len(tool_executor.calls) == 2
    assert tool_executor.remaining_response_count == 1
    assert result.step_count == 2
    assert len(result.trajectory) == 2
    assert result.completed is False
    assert result.termination_reason is AgentTerminationReason.MAX_STEPS
    assert result.final_model_response is second_response
    assert result.final_messages is result.steps[-1].next_messages


def test_loop_preserves_scripted_step_results_and_trajectory_objects() -> None:
    request = make_request(with_options=False)
    history = tuple(request.messages)
    first = make_direct_step(
        "response-1",
        with_tool=True,
        history=history,
    )
    second = make_direct_step(
        "response-2",
        history=first.next_messages,
    )
    step_runner = RecordingStepRunner([first, second])

    result = AgentLoopRunner(cast(AgentStepRunner, step_runner)).run(
        request,
        max_steps=3,
    )

    assert result.steps[0] is first
    assert result.steps[1] is second
    assert step_runner.requests[0] is request
    assert step_runner.requests[1] is not request
    assert step_runner.requests[1].messages == list(first.next_messages)
    assert all(
        actual is expected
        for actual, expected in zip(
            step_runner.requests[1].messages,
            first.next_messages,
            strict=True,
        )
    )
    assert result.trajectory[0].messages[0] is first.appended_messages[0]
    assert result.trajectory[0].messages[1] is first.appended_messages[1]
    assert result.trajectory[0].tool_calls[0] is first.tool_records[0]
    assert result.trajectory[1].messages[0] is second.appended_messages[0]
    assert result.final_messages is second.next_messages
    assert result.final_model_response is second.model_response


@pytest.mark.parametrize(
    "error_type",
    [
        ModelClientError,
        ModelAuthenticationError,
        ModelRateLimitError,
        ModelTimeoutError,
        ModelConnectionError,
        ModelResponseError,
    ],
)
def test_model_errors_propagate_unchanged(
    error_type: type[ModelClientError],
) -> None:
    cause = RuntimeError("provider cause")
    error = error_type("model failure")
    error.__cause__ = cause
    model_client = FakeModelClient([make_response("unused")], error=error)
    tool_executor = FakeToolExecutor([()])

    with pytest.raises(error_type) as captured:
        AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
            make_request(), max_steps=3
        )

    assert captured.value is error
    assert captured.value.__cause__ is cause
    assert len(model_client.requests) == 1
    assert tool_executor.calls == []


@pytest.mark.parametrize("error_type", [ToolExecutorError, ToolRegistrationError])
def test_tool_errors_propagate_unchanged(
    error_type: type[ToolExecutorError],
) -> None:
    call = make_call()
    response = make_response(
        "response-1",
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call]),
    )
    cause = RuntimeError("executor cause")
    error = error_type("tool failure")
    error.__cause__ = cause
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([()], error=error)

    with pytest.raises(error_type) as captured:
        AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
            make_request(), max_steps=3
        )

    assert captured.value is error
    assert captured.value.__cause__ is cause
    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1


def test_agent_step_error_propagates_unchanged() -> None:
    call = make_call()
    response = make_response(
        "response-1",
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call]),
    )
    mismatched_record = ToolCallRecord(
        call_id="wrong-call",
        tool_name="lookup",
        arguments={},
        result="wrong",
    )
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([(mismatched_record,)])

    with pytest.raises(AgentStepError) as captured:
        AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
            make_request(), max_steps=3
        )

    assert str(captured.value) == (
        "Tool executor returned records that do not match the requested tool calls."
    )
    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1


def test_fake_model_assertion_error_propagates_without_retry() -> None:
    model_client = FakeModelClient([])
    tool_executor = FakeToolExecutor([])

    with pytest.raises(AssertionError, match="no responses remaining"):
        AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
            make_request(), max_steps=3
        )

    assert len(model_client.requests) == 1
    assert tool_executor.calls == []


def test_fake_tool_assertion_error_propagates_without_retry() -> None:
    call = make_call()
    response = make_response(
        "response-1",
        ConversationMessage(role=MessageRole.ASSISTANT, tool_calls=[call]),
    )
    model_client = FakeModelClient([response])
    tool_executor = FakeToolExecutor([])

    with pytest.raises(AssertionError, match="no responses remaining"):
        AgentLoopRunner(AgentStepRunner(model_client, tool_executor)).run(
            make_request(), max_steps=3
        )

    assert len(model_client.requests) == 1
    assert len(tool_executor.calls) == 1


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_process_control_exceptions_propagate_unchanged(
    error_type: type[BaseException],
) -> None:
    error = error_type("stop")
    step_runner = RecordingStepRunner([error, make_direct_step()])

    with pytest.raises(error_type) as captured:
        AgentLoopRunner(cast(AgentStepRunner, step_runner)).run(
            make_request(),
            max_steps=3,
        )

    assert captured.value is error
    assert len(step_runner.requests) == 1


def test_exception_on_later_step_stops_without_partial_result_or_retry() -> None:
    first = make_direct_step("response-1", with_tool=True)
    error = AssertionError("second step failed")
    step_runner = RecordingStepRunner([first, error, make_direct_step()])

    with pytest.raises(AssertionError) as captured:
        AgentLoopRunner(cast(AgentStepRunner, step_runner)).run(
            make_request(),
            max_steps=3,
        )

    assert captured.value is error
    assert len(step_runner.requests) == 2


def test_run_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = make_request()
    response = make_response("response-1")
    runner = AgentLoopRunner(
        AgentStepRunner(FakeModelClient([response]), FakeToolExecutor([]))
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    result = runner.run(request, max_steps=1)

    assert result.final_model_response is response


def test_run_does_not_modify_global_random_state() -> None:
    state_before = random.getstate()

    AgentLoopRunner(
        AgentStepRunner(
            FakeModelClient([make_response("response-1")]),
            FakeToolExecutor([]),
        )
    ).run(make_request(), max_steps=1)

    assert random.getstate() == state_before
