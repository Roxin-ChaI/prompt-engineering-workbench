"""Offline tests for the provider-neutral tool execution boundary."""

import builtins
import os
import random
import socket
from collections.abc import Mapping
from typing import cast

import pytest

from prompt_engineering_workbench.exceptions import (
    PromptEngineeringWorkbenchError,
    ToolExecutorError,
    ToolRegistrationError,
)
from prompt_engineering_workbench.models import ModelToolCall, ToolCallRecord
from prompt_engineering_workbench.tool_executor import (
    LocalToolExecutor,
    ToolArguments,
    ToolExecutor,
    ToolHandler,
)
from tests.fakes.fake_tool_executor import FakeToolExecutor


def make_call(
    *,
    call_id: str = "call-1",
    tool_name: str = "echo",
    arguments_json: str = "{}",
) -> ModelToolCall:
    """Build one structured model tool call."""
    return ModelToolCall(
        call_id=call_id,
        tool_name=tool_name,
        arguments_json=arguments_json,
    )


def make_record(call_id: str = "call-1") -> ToolCallRecord:
    """Build one successful tool execution record."""
    return ToolCallRecord(
        call_id=call_id,
        tool_name="echo",
        arguments={},
        result="ok",
    )


def result_executor(value: object) -> LocalToolExecutor:
    """Build an executor whose only handler returns a fixed value."""

    def handler(arguments: ToolArguments) -> object:
        return value

    return LocalToolExecutor({"echo": handler})


def test_tool_executor_supports_runtime_checks() -> None:
    assert isinstance(result_executor("ok"), ToolExecutor)


def test_local_tool_executor_satisfies_protocol() -> None:
    executor: ToolExecutor = result_executor("ok")

    assert executor.execute((make_call(),))[0].result == "ok"


def test_fake_tool_executor_satisfies_protocol() -> None:
    fake: ToolExecutor = FakeToolExecutor([(make_record(),)])

    assert isinstance(fake, ToolExecutor)
    assert fake.execute((make_call(),))[0].result == "ok"


def test_object_without_execute_does_not_satisfy_protocol() -> None:
    assert not isinstance(object(), ToolExecutor)


def test_tool_executor_errors_extend_application_error() -> None:
    assert issubclass(ToolExecutorError, PromptEngineeringWorkbenchError)
    assert issubclass(ToolRegistrationError, ToolExecutorError)


def test_empty_handler_mapping_is_valid() -> None:
    executor = LocalToolExecutor({})

    assert executor.execute(()) == ()


def test_valid_handler_registration_succeeds() -> None:
    record = result_executor("registered").execute((make_call(),))[0]

    assert record.result == "registered"
    assert record.error is None


@pytest.mark.parametrize("tool_name", ["", " ", "\t", " echo", "echo ", " echo "])
def test_invalid_string_tool_names_are_rejected(tool_name: str) -> None:
    with pytest.raises(ToolRegistrationError):
        LocalToolExecutor({tool_name: lambda arguments: "unused"})


def test_non_string_tool_name_is_rejected() -> None:
    handlers = cast(
        Mapping[str, ToolHandler],
        {7: lambda arguments: "unused"},
    )

    with pytest.raises(ToolRegistrationError, match="must be a string"):
        LocalToolExecutor(handlers)


def test_non_callable_handler_is_rejected_without_repr_leak() -> None:
    class SensitiveNonCallable:
        def __repr__(self) -> str:
            return "SENSITIVE-HANDLER-STATE"

    handler = cast(ToolHandler, SensitiveNonCallable())

    with pytest.raises(ToolRegistrationError) as exc_info:
        LocalToolExecutor({"echo": handler})

    message = str(exc_info.value)
    assert "must be callable" in message
    assert "SENSITIVE-HANDLER-STATE" not in message


def test_constructor_does_not_modify_handler_mapping() -> None:
    def handler(arguments: ToolArguments) -> object:
        return "ok"

    handlers = {"echo": handler}
    before = handlers.copy()

    LocalToolExecutor(handlers)

    assert handlers == before
    assert handlers["echo"] is handler


def test_handler_mapping_is_snapshotted_at_construction() -> None:
    def first(arguments: ToolArguments) -> object:
        return "first-original"

    def second(arguments: ToolArguments) -> object:
        return "second-original"

    handlers = {"first": first, "second": second}
    executor = LocalToolExecutor(handlers)

    handlers["first"] = lambda arguments: "replacement"
    del handlers["second"]
    handlers["third"] = lambda arguments: "added-later"

    records = executor.execute(
        (
            make_call(call_id="call-1", tool_name="first"),
            make_call(call_id="call-2", tool_name="second"),
            make_call(call_id="call-3", tool_name="third"),
        )
    )

    assert [record.result for record in records] == [
        "first-original",
        "second-original",
        None,
    ]
    assert records[2].error == "Unknown tool: third."


def test_empty_tool_calls_returns_empty_tuple() -> None:
    assert result_executor("unused").execute(()) == ()


def test_single_call_preserves_identity_fields_and_arguments() -> None:
    call = make_call(
        call_id="provider-call-7",
        tool_name="echo",
        arguments_json='{"query":"hello"}',
    )

    record = result_executor("done").execute((call,))[0]

    assert record.call_id == "provider-call-7"
    assert record.tool_name == "echo"
    assert record.arguments == {"query": "hello"}
    assert record.result == "done"
    assert record.error is None


def test_multiple_calls_execute_sequentially_and_preserve_order() -> None:
    execution_order: list[int] = []

    def ordered(arguments: ToolArguments) -> object:
        position = arguments["position"]
        assert isinstance(position, int)
        execution_order.append(position)
        return {"position": position}

    calls = tuple(
        make_call(
            call_id=f"call-{position}",
            arguments_json=f'{{"position":{position}}}',
        )
        for position in (1, 2, 3)
    )

    records = LocalToolExecutor({"echo": ordered}).execute(calls)

    assert execution_order == [1, 2, 3]
    assert len(records) == len(calls)
    assert [record.call_id for record in records] == [
        "call-1",
        "call-2",
        "call-3",
    ]
    assert [record.tool_name for record in records] == ["echo", "echo", "echo"]


def test_execute_does_not_modify_input_tuple_or_calls() -> None:
    first = make_call(call_id="call-1", arguments_json='{"value":1}')
    second = make_call(call_id="call-2", arguments_json='{"value":2}')
    calls = (first, second)
    before = tuple(call.model_dump() for call in calls)

    result_executor("ok").execute(calls)

    assert calls == (first, second)
    assert calls[0] is first
    assert calls[1] is second
    assert tuple(call.model_dump() for call in calls) == before


def test_valid_nested_unicode_and_array_arguments_are_preserved() -> None:
    received: list[ToolArguments] = []

    def capture(arguments: ToolArguments) -> object:
        received.append(arguments)
        return "captured"

    raw = '{"query":"\u96ea","filters":{"active":true},"items":[1,2,null]}'
    call = make_call(arguments_json=raw)

    record = LocalToolExecutor({"echo": capture}).execute((call,))[0]

    expected = {
        "query": "\u96ea",
        "filters": {"active": True},
        "items": [1, 2, None],
    }
    assert received == [expected]
    assert record.arguments == expected
    assert call.arguments_json == raw


def test_handler_mutation_does_not_change_recorded_arguments() -> None:
    received: list[ToolArguments] = []

    def mutate(arguments: ToolArguments) -> object:
        received.append(arguments)
        nested = arguments["nested"]
        items = arguments["items"]
        assert isinstance(nested, dict)
        assert isinstance(items, list)
        nested["changed"] = True
        items.append(3)
        arguments["added"] = "handler-only"
        return "mutated"

    call = make_call(arguments_json='{"nested":{"value":1},"items":[1,2]}')

    record = LocalToolExecutor({"echo": mutate}).execute((call,))[0]

    assert record.arguments == {"nested": {"value": 1}, "items": [1, 2]}
    assert received[0] is not record.arguments
    assert received[0]["nested"] is not record.arguments["nested"]
    assert received[0]["items"] is not record.arguments["items"]


def test_invalid_json_returns_stable_error_without_calling_handler() -> None:
    call_count = 0

    def handler(arguments: ToolArguments) -> object:
        nonlocal call_count
        call_count += 1
        return "unused"

    raw = '{"secret":"SENSITIVE-INVALID-JSON"'
    record = LocalToolExecutor({"echo": handler}).execute(
        (make_call(arguments_json=raw),)
    )[0]

    assert call_count == 0
    assert record.arguments == {}
    assert record.result is None
    assert record.error == "Invalid tool arguments JSON."
    assert raw not in record.error
    assert "SENSITIVE-INVALID-JSON" not in record.error


@pytest.mark.parametrize(
    "arguments_json",
    ["[]", '"text"', "42", "true", "null"],
)
def test_non_object_json_returns_stable_error(arguments_json: str) -> None:
    call_count = 0

    def handler(arguments: ToolArguments) -> object:
        nonlocal call_count
        call_count += 1
        return "unused"

    record = LocalToolExecutor({"echo": handler}).execute(
        (make_call(arguments_json=arguments_json),)
    )[0]

    assert call_count == 0
    assert record.arguments == {}
    assert record.result is None
    assert record.error == "Tool arguments must be a JSON object."
    assert arguments_json not in record.error


def test_unknown_tool_preserves_arguments_without_calling_other_handler() -> None:
    call_count = 0

    def registered(arguments: ToolArguments) -> object:
        nonlocal call_count
        call_count += 1
        return "wrong handler"

    record = LocalToolExecutor({"known": registered}).execute(
        (
            make_call(
                tool_name="missing",
                arguments_json='{"query":"SENSITIVE-ARGUMENT"}',
            ),
        )
    )[0]

    assert call_count == 0
    assert record.arguments == {"query": "SENSITIVE-ARGUMENT"}
    assert record.result is None
    assert record.error == "Unknown tool: missing."
    assert "SENSITIVE-ARGUMENT" not in record.error


def test_unknown_tool_does_not_stop_later_calls() -> None:
    executor = LocalToolExecutor({"echo": lambda arguments: "later-success"})

    records = executor.execute(
        (
            make_call(call_id="call-1", tool_name="missing"),
            make_call(call_id="call-2", tool_name="echo"),
        )
    )

    assert records[0].error == "Unknown tool: missing."
    assert records[1].result == "later-success"


def test_each_failure_kind_allows_later_calls() -> None:
    def fail(arguments: ToolArguments) -> object:
        raise ValueError("hidden")

    executor = LocalToolExecutor(
        {
            "echo": lambda arguments: "success",
            "fail": fail,
            "empty": lambda arguments: " ",
            "bad_result": lambda arguments: {1},
        }
    )

    records = executor.execute(
        (
            make_call(call_id="call-1", arguments_json="{"),
            make_call(call_id="call-2", arguments_json="[]"),
            make_call(call_id="call-3", tool_name="missing"),
            make_call(call_id="call-4", tool_name="fail"),
            make_call(call_id="call-5", tool_name="empty"),
            make_call(call_id="call-6", tool_name="bad_result"),
            make_call(call_id="call-7"),
        )
    )

    assert [record.error for record in records[:-1]] == [
        "Invalid tool arguments JSON.",
        "Tool arguments must be a JSON object.",
        "Unknown tool: missing.",
        "Tool execution failed: ValueError.",
        "Tool returned an empty result.",
        "Tool result is not JSON serializable.",
    ]
    assert records[-1].result == "success"
    assert [record.call_id for record in records] == [
        f"call-{index}" for index in range(1, 8)
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain result", "plain result"),
        ("\u4f60\u597d", "\u4f60\u597d"),
        ('{"already":"json text"}', '{"already":"json text"}'),
    ],
)
def test_string_results_are_returned_without_json_encoding(
    value: str,
    expected: str,
) -> None:
    record = result_executor(value).execute((make_call(),))[0]

    assert record.result == expected
    assert record.error is None


def test_model_whitespace_normalization_applies_to_string_result() -> None:
    record = result_executor("  padded result  ").execute((make_call(),))[0]

    assert record.result == "padded result"


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_empty_string_results_become_stable_errors(value: str) -> None:
    record = result_executor(value).execute((make_call(),))[0]

    assert record.result is None
    assert record.error == "Tool returned an empty result."


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"z": 1, "a": "\u96ea"}, '{"a":"\u96ea","z":1}'),
        ([1, True, None], "[1,true,null]"),
        (7, "7"),
        (1.25, "1.25"),
        (True, "true"),
        (None, "null"),
    ],
)
def test_non_string_results_use_deterministic_json(
    value: object,
    expected: str,
) -> None:
    record = result_executor(value).execute((make_call(),))[0]

    assert record.result == expected
    assert record.error is None


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        b"bytes",
        {1, 2},
        object(),
    ],
)
def test_non_serializable_results_become_stable_errors(value: object) -> None:
    call = make_call(arguments_json='{"kept":1}')
    record = result_executor(value).execute((call,))[0]

    assert record.arguments == {"kept": 1}
    assert record.result is None
    assert record.error == "Tool result is not JSON serializable."


def test_non_serializable_result_does_not_fall_back_to_string_conversion() -> None:
    class StringConversionTrap:
        def __init__(self) -> None:
            self.string_calls = 0

        def __str__(self) -> str:
            self.string_calls += 1
            return "forbidden fallback"

    value = StringConversionTrap()

    record = result_executor(value).execute((make_call(),))[0]

    assert value.string_calls == 0
    assert record.result is None
    assert record.error == "Tool result is not JSON serializable."


@pytest.mark.parametrize(
    "error",
    [ValueError("SECRET-VALUE"), RuntimeError("SECRET-RUNTIME")],
)
def test_handler_exceptions_become_redacted_error_records(error: Exception) -> None:
    def fail(arguments: ToolArguments) -> object:
        raise error

    call = make_call(arguments_json='{"secret":"SENSITIVE-ARGUMENT"}')
    record = LocalToolExecutor({"echo": fail}).execute((call,))[0]

    assert record.arguments == {"secret": "SENSITIVE-ARGUMENT"}
    assert record.result is None
    assert record.error == f"Tool execution failed: {type(error).__name__}."
    assert str(error) not in record.error
    assert "SENSITIVE-ARGUMENT" not in record.error


def test_handler_failure_continues_without_retrying() -> None:
    attempts = 0

    def fail(arguments: ToolArguments) -> object:
        nonlocal attempts
        attempts += 1
        raise ValueError("do not expose")

    executor = LocalToolExecutor(
        {
            "fail": fail,
            "succeed": lambda arguments: "success",
        }
    )

    records = executor.execute(
        (
            make_call(call_id="call-1", tool_name="fail"),
            make_call(call_id="call-2", tool_name="succeed"),
        )
    )

    assert attempts == 1
    assert records[0].error == "Tool execution failed: ValueError."
    assert records[1].result == "success"


@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt(), SystemExit(), GeneratorExit()],
)
def test_process_control_exceptions_propagate(error: BaseException) -> None:
    def stop(arguments: ToolArguments) -> object:
        raise error

    executor = LocalToolExecutor({"echo": stop})

    with pytest.raises(type(error)):
        executor.execute((make_call(),))


def test_fake_returns_responses_in_order_and_tracks_remaining_count() -> None:
    first = (make_record("call-1"),)
    second = (make_record("call-2"),)
    fake = FakeToolExecutor([first, second])

    assert fake.remaining_response_count == 2
    assert fake.execute((make_call(call_id="request-1"),)) is first
    assert fake.remaining_response_count == 1
    assert fake.execute((make_call(call_id="request-2"),)) is second
    assert fake.remaining_response_count == 0


def test_fake_records_original_tuple_without_modifying_it() -> None:
    calls = (
        make_call(call_id="call-1", arguments_json='{"value":1}'),
        make_call(call_id="call-2", arguments_json='{"value":2}'),
    )
    before = tuple(call.model_dump() for call in calls)
    fake = FakeToolExecutor([()])

    fake.execute(calls)

    assert fake.calls == [calls]
    assert fake.calls[0] is calls
    assert fake.calls[0][0] is calls[0]
    assert tuple(call.model_dump() for call in calls) == before


def test_fake_fails_clearly_when_responses_are_exhausted() -> None:
    fake = FakeToolExecutor([])

    with pytest.raises(AssertionError, match="no responses remaining"):
        fake.execute((make_call(),))


def test_fake_raises_configured_project_error() -> None:
    error = ToolExecutorError("configured test failure")
    fake = FakeToolExecutor([()], error=error)
    calls = (make_call(),)

    with pytest.raises(ToolExecutorError) as exc_info:
        fake.execute(calls)

    assert exc_info.value is error
    assert fake.calls[0] is calls
    assert fake.remaining_response_count == 1


def test_executors_do_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_effect)
    monkeypatch.setattr(builtins, "open", fail_effect)
    monkeypatch.setattr(socket, "create_connection", fail_effect)

    local_record = result_executor("offline").execute((make_call(),))[0]
    fake_record = FakeToolExecutor([(make_record(),)]).execute((make_call(),))[0]

    assert local_record.result == "offline"
    assert fake_record.result == "ok"


def test_executors_do_not_modify_global_random_state() -> None:
    state_before = random.getstate()

    result_executor("offline").execute((make_call(),))
    FakeToolExecutor([(make_record(),)]).execute((make_call(),))

    assert random.getstate() == state_before
