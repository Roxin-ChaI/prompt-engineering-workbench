"""Offline tests for explicitly gated controlled DeepSeek verification."""

import builtins
from dataclasses import FrozenInstanceError, fields

import pytest

import prompt_engineering_workbench.deepseek_e2e as e2e
from prompt_engineering_workbench.config import Settings
from prompt_engineering_workbench.exceptions import (
    DeepSeekE2EError,
    ModelClientError,
    ToolExecutorError,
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
)
from tests.fakes.fake_model_client import FakeModelClient


def make_usage(
    prompt_tokens: int = 3,
    completion_tokens: int = 2,
) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def make_first_response(
    *,
    tool_calls: list[ModelToolCall] | None = None,
    reasoning_content: str | None = "private thinking",
    usage: TokenUsage | None = None,
    include_usage: bool = True,
) -> ModelResponse:
    if tool_calls is None:
        tool_calls = [
            ModelToolCall(
                call_id="call-1",
                tool_name="multiply_integers",
                arguments_json='{"a":6,"b":7}',
            )
        ]
    return ModelResponse(
        response_id="response-1",
        model="deepseek-v4-flash",
        message=ConversationMessage(
            role=MessageRole.ASSISTANT,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        ),
        finish_reason="tool_calls",
        usage=(usage or make_usage()) if include_usage else None,
    )


def make_final_response(
    *,
    content: str = "PEW_E2E_42",
    tool_calls: list[ModelToolCall] | None = None,
    include_usage: bool = True,
) -> ModelResponse:
    return ModelResponse(
        response_id="response-2",
        model="deepseek-v4-flash",
        message=ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls or [],
        ),
        finish_reason="stop",
        usage=make_usage(8, 1) if include_usage else None,
    )


def make_success_client() -> FakeModelClient:
    return FakeModelClient([make_first_response(), make_final_response()])


def make_summary(**overrides: object) -> e2e.DeepSeekE2ESummary:
    values: dict[str, object] = {
        "request_count": 2,
        "tool_call_count": 1,
        "reasoning_verified": True,
        "final_answer_verified": True,
        "prompt_tokens": 11,
        "completion_tokens": 3,
        "total_tokens": 14,
    }
    values.update(overrides)
    return e2e.DeepSeekE2ESummary(**values)


def test_summary_is_frozen_slotted_and_redacted() -> None:
    summary = make_summary()
    field_names = {field.name for field in fields(e2e.DeepSeekE2ESummary)}

    assert not hasattr(summary, "__dict__")
    assert field_names == {
        "request_count",
        "tool_call_count",
        "reasoning_verified",
        "final_answer_verified",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }
    assert not field_names.intersection(
        {"api_key", "content", "reasoning_content", "tool_arguments", "response_id"}
    )
    with pytest.raises(FrozenInstanceError):
        summary.request_count = 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"request_count": 1},
        {"tool_call_count": 2},
        {"reasoning_verified": False},
        {"final_answer_verified": False},
        {"prompt_tokens": -1},
        {"completion_tokens": True},
        {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0},
        {"total_tokens": 15},
    ],
)
def test_summary_rejects_invalid_contracts(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        make_summary(**overrides)


def test_multiply_integers_is_deterministic_without_mutation() -> None:
    arguments: dict[str, object] = {"a": 6, "b": 7}
    before = arguments.copy()

    assert e2e._multiply_integers(arguments) == {
        "product": 42,
        "verification_token": "PEW_E2E_42",
    }
    assert arguments == before


@pytest.mark.parametrize(
    "arguments",
    [
        {"a": True, "b": 7},
        {"a": 6, "b": False},
        {"a": "6", "b": 7},
        {"a": 6, "b": 7.0},
        {"a": 6},
    ],
)
def test_multiply_integers_rejects_non_integer_inputs(
    arguments: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="must be integers"):
        e2e._multiply_integers(arguments)


def test_multiply_integers_has_no_file_or_network_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    assert e2e._multiply_integers({"a": 6, "b": 7})["product"] == 42


def test_successful_two_request_chain_preserves_history_and_options() -> None:
    client = make_success_client()

    summary = e2e.run_controlled_deepseek_e2e(client)

    assert summary == make_summary()
    assert len(client.requests) == 2
    first_request, second_request = client.requests
    assert first_request is not second_request
    assert first_request.thinking is ThinkingMode.ENABLED
    assert first_request.reasoning_effort is ReasoningEffort.HIGH
    assert first_request.tool_choice is None
    assert first_request.max_tokens == 256
    assert len(first_request.tools) == 1
    assert first_request.tools[0].name == "multiply_integers"
    assert [parameter.name for parameter in first_request.tools[0].parameters] == [
        "a",
        "b",
    ]
    assert all(parameter.required for parameter in first_request.tools[0].parameters)
    assert second_request.thinking is ThinkingMode.ENABLED
    assert second_request.reasoning_effort is ReasoningEffort.HIGH
    assert second_request.tool_choice is None
    assert second_request.max_tokens == 256
    assert second_request.tools == []
    assert len(second_request.messages) == 4
    assert second_request.messages[0] is first_request.messages[0]
    assert second_request.messages[1] is first_request.messages[1]
    assistant = second_request.messages[2]
    tool_message = second_request.messages[3]
    assert assistant is not first_request.messages[0]
    assert assistant.reasoning_content == "private thinking"
    assert len(assistant.tool_calls) == 1
    assert assistant.tool_calls[0].tool_name == "multiply_integers"
    assert tool_message.role is MessageRole.TOOL
    assert tool_message.tool_call_id == assistant.tool_calls[0].call_id
    assert tool_message.name == "multiply_integers"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("missing_tool", "DeepSeek E2E did not produce the expected tool call."),
        ("multiple_tools", "DeepSeek E2E did not produce the expected tool call."),
        ("wrong_tool", "DeepSeek E2E did not produce the expected tool call."),
        (
            "wrong_arguments",
            "DeepSeek E2E tool execution did not produce the expected result.",
        ),
        (
            "tool_error",
            "DeepSeek E2E tool execution did not produce the expected result.",
        ),
        (
            "missing_reasoning",
            "DeepSeek E2E did not preserve thinking-mode reasoning.",
        ),
        ("missing_first_usage", "DeepSeek E2E did not return valid token usage."),
        (
            "second_tool",
            "DeepSeek E2E did not produce the expected final answer.",
        ),
        (
            "wrong_final",
            "DeepSeek E2E did not produce the expected final answer.",
        ),
        ("missing_second_usage", "DeepSeek E2E did not return valid token usage."),
    ],
)
def test_contract_failures_are_stable_and_redacted(
    case: str,
    expected: str,
) -> None:
    normal_call = ModelToolCall(
        call_id="call-1",
        tool_name="multiply_integers",
        arguments_json='{"a":6,"b":7}',
    )
    first = make_first_response()
    second = make_final_response()
    if case == "missing_tool":
        first = make_first_response(tool_calls=[])
    elif case == "multiple_tools":
        first = make_first_response(
            tool_calls=[
                normal_call,
                normal_call.model_copy(update={"call_id": "call-2"}),
            ]
        )
    elif case == "wrong_tool":
        first = make_first_response(
            tool_calls=[normal_call.model_copy(update={"tool_name": "other"})]
        )
    elif case == "wrong_arguments":
        first = make_first_response(
            tool_calls=[
                normal_call.model_copy(update={"arguments_json": '{"a":7,"b":6}'})
            ]
        )
    elif case == "tool_error":
        first = make_first_response(
            tool_calls=[
                normal_call.model_copy(update={"arguments_json": '{"a":true,"b":7}'})
            ]
        )
    elif case == "missing_reasoning":
        first = make_first_response(reasoning_content=None)
    elif case == "missing_first_usage":
        first = make_first_response(include_usage=False)
    elif case == "second_tool":
        second = make_final_response(tool_calls=[normal_call])
    elif case == "wrong_final":
        second = make_final_response(content="private wrong output")
    else:
        second = make_final_response(include_usage=False)

    with pytest.raises(DeepSeekE2EError) as captured:
        e2e.run_controlled_deepseek_e2e(FakeModelClient([first, second]))

    assert str(captured.value) == expected
    assert "private thinking" not in str(captured.value)
    assert "private wrong output" not in str(captured.value)
    assert '{"a":' not in str(captured.value)


def test_wrong_tool_result_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        e2e,
        "_multiply_integers",
        lambda arguments: {"product": 41, "verification_token": "wrong"},
    )
    with pytest.raises(DeepSeekE2EError) as captured:
        e2e.run_controlled_deepseek_e2e(make_success_client())
    assert str(captured.value) == (
        "DeepSeek E2E tool execution did not produce the expected result."
    )


def test_model_client_error_propagates_without_retry() -> None:
    error = ModelClientError("private provider body")
    client = FakeModelClient([], error=error)

    with pytest.raises(ModelClientError) as captured:
        e2e.run_controlled_deepseek_e2e(client)

    assert captured.value is error
    assert len(client.requests) == 1


def test_assertion_error_propagates_without_third_request() -> None:
    client = FakeModelClient([make_first_response()])

    with pytest.raises(AssertionError, match="no responses remaining"):
        e2e.run_controlled_deepseek_e2e(client)

    assert len(client.requests) == 2


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_process_control_errors_propagate(error_type: type[BaseException]) -> None:
    error = error_type("stop")

    class RaisingClient:
        def complete(self, request: ModelRequest) -> ModelResponse:
            raise error

    with pytest.raises(error_type) as captured:
        e2e.run_controlled_deepseek_e2e(RaisingClient())
    assert captured.value is error


def test_tool_executor_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ToolExecutorError("executor failed")

    class RaisingExecutor:
        def __init__(self, handlers: object) -> None:
            pass

        def execute(
            self,
            tool_calls: tuple[ModelToolCall, ...],
        ) -> tuple[object, ...]:
            raise error

    monkeypatch.setattr(e2e, "LocalToolExecutor", RaisingExecutor)
    with pytest.raises(ToolExecutorError) as captured:
        e2e.run_controlled_deepseek_e2e(make_success_client())
    assert captured.value is error


def test_main_requires_explicit_confirmation_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden() -> None:
        raise AssertionError("client construction forbidden")

    monkeypatch.setattr(e2e, "_create_live_model_client", forbidden)
    with pytest.raises(SystemExit) as captured:
        e2e.main([])
    assert captured.value.code == 2


def test_main_success_output_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        e2e,
        "_create_live_model_client",
        lambda: (make_success_client(), "deepseek-v4-flash"),
    )

    assert e2e.main(["--confirm-live-api"]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == (
        "deepseek-e2e-ok\n"
        "model=deepseek-v4-flash\n"
        "requests=2\n"
        "tool_calls=1\n"
        "reasoning_content=verified\n"
        "final_answer=verified\n"
        "prompt_tokens=11\n"
        "completion_tokens=3\n"
        "total_tokens=14\n"
    )
    assert "PEW_E2E_42" not in captured.out
    assert "private thinking" not in captured.out
    assert '{"a":' not in captured.out


def test_main_project_error_is_one_redacted_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> None:
        raise DeepSeekE2EError(
            "DeepSeek E2E did not produce the expected final answer."
        )

    monkeypatch.setattr(e2e, "_create_live_model_client", fail)
    assert e2e.main(["--confirm-live-api"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "error: DeepSeek E2E did not produce the expected final answer.\n"
    )
    assert "Traceback" not in captured.err


def test_main_model_error_hides_provider_body(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = FakeModelClient([], error=ModelClientError("private response body"))
    monkeypatch.setattr(
        e2e,
        "_create_live_model_client",
        lambda: (client, "deepseek-v4-flash"),
    )

    assert e2e.main(["--confirm-live-api"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ("error: DeepSeek E2E request failed (ModelClientError).\n")
    assert "private response body" not in captured.err
    assert "Traceback" not in captured.err


def test_live_client_boundary_rejects_other_model_before_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        e2e,
        "load_settings",
        lambda: Settings(api_key="offline-placeholder", model="other-model"),
    )

    def forbidden(settings: Settings) -> None:
        raise AssertionError("client must not be constructed")

    monkeypatch.setattr(e2e, "DeepSeekModelClient", forbidden)
    with pytest.raises(DeepSeekE2EError, match="requires deepseek-v4-flash"):
        e2e._create_live_model_client()
