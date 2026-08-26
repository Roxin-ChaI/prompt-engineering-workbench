"""Offline tests for task-scoped environment boundaries."""

import builtins
import os
import socket
import subprocess
from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from prompt_engineering_workbench.environment import (
    EnvironmentProvider,
    EnvironmentSession,
    LocalTaskEnvironmentProvider,
)
from prompt_engineering_workbench.exceptions import (
    ExperimentOrchestrationError,
    ToolRegistrationError,
)
from prompt_engineering_workbench.models import (
    EnvironmentName,
    ModelToolCall,
    TaskDefinition,
    ToolDefinition,
)
from prompt_engineering_workbench.tool_executor import ToolExecutor, ToolHandler
from tests.fakes.fake_environment import FakeEnvironmentProvider
from tests.fakes.fake_tool_executor import FakeToolExecutor


def make_task(
    task_id: str = "task-1",
    environment: EnvironmentName = EnvironmentName.AIRLINE,
) -> TaskDefinition:
    """Build one immutable task definition."""
    return TaskDefinition(
        task_id=task_id,
        environment=environment,
        instruction=f"Complete {task_id}.",
    )


def make_tool(name: str = "lookup") -> ToolDefinition:
    """Build one declarative tool."""
    return ToolDefinition(
        name=name,
        description=f"Use {name}.",
        parameters=[],
    )


def make_session(
    task: TaskDefinition | None = None,
    tools: tuple[ToolDefinition, ...] | None = None,
    executor: ToolExecutor | None = None,
) -> EnvironmentSession:
    """Build one valid environment session."""
    return EnvironmentSession(
        task=task or make_task(),
        tools=tools if tools is not None else (make_tool(),),
        tool_executor=executor or FakeToolExecutor([()]),
    )


def test_environment_session_preserves_fields_and_derived_properties() -> None:
    task = make_task()
    tools = (make_tool("first"), make_tool("second"))
    executor = FakeToolExecutor([()])
    task_before = task.model_dump()
    tools_before = tuple(tool.model_dump() for tool in tools)

    session = EnvironmentSession(
        task=task,
        tools=tools,
        tool_executor=executor,
    )

    assert session.task is task
    assert session.tools is tools
    assert session.tool_executor is executor
    assert session.task_id == "task-1"
    assert session.environment is EnvironmentName.AIRLINE
    assert [tool.name for tool in session.tools] == ["first", "second"]
    assert task.model_dump() == task_before
    assert tuple(tool.model_dump() for tool in tools) == tools_before
    assert executor.calls == []


def test_environment_session_is_frozen_slotted_and_scope_limited() -> None:
    session = make_session()

    assert not hasattr(session, "__dict__")
    assert set(EnvironmentSession.__slots__) == {
        "task",
        "tools",
        "tool_executor",
    }
    assert {field.name for field in fields(EnvironmentSession)} == {
        "task",
        "tools",
        "tool_executor",
    }
    assert not hasattr(session, "reward")
    assert not hasattr(session, "completed")
    assert not hasattr(session, "trajectory")
    assert not hasattr(session, "reset")
    assert not hasattr(session, "close")

    with pytest.raises(FrozenInstanceError):
        session.tools = ()


def test_environment_session_allows_empty_tools_without_execution() -> None:
    executor = FakeToolExecutor([()])

    session = make_session(tools=(), executor=executor)

    assert session.tools == ()
    assert executor.calls == []
    assert executor.remaining_response_count == 1


def test_environment_session_rejects_duplicate_tool_names() -> None:
    first = make_tool("duplicate")
    second = make_tool("duplicate")

    with pytest.raises(
        ValueError,
        match="Environment tools must have unique names",
    ):
        make_session(tools=(first, second))


def test_environment_session_rejects_invalid_task_type() -> None:
    with pytest.raises(TypeError, match="task must be a TaskDefinition"):
        EnvironmentSession(
            task=cast(TaskDefinition, object()),
            tools=(),
            tool_executor=FakeToolExecutor([()]),
        )


def test_environment_session_rejects_tools_list() -> None:
    with pytest.raises(
        TypeError,
        match="tools must be a tuple of ToolDefinition objects",
    ):
        EnvironmentSession(
            task=make_task(),
            tools=cast(tuple[ToolDefinition, ...], [make_tool()]),
            tool_executor=FakeToolExecutor([()]),
        )


def test_environment_session_rejects_non_tool_tuple_element() -> None:
    with pytest.raises(
        TypeError,
        match="tools must be a tuple of ToolDefinition objects",
    ):
        EnvironmentSession(
            task=make_task(),
            tools=cast(tuple[ToolDefinition, ...], (make_tool(), object())),
            tool_executor=FakeToolExecutor([()]),
        )


def test_environment_session_rejects_non_executor() -> None:
    with pytest.raises(
        TypeError,
        match="tool_executor must satisfy ToolExecutor",
    ):
        EnvironmentSession(
            task=make_task(),
            tools=(),
            tool_executor=cast(ToolExecutor, object()),
        )


def test_environment_provider_runtime_protocol_checks() -> None:
    provider = FakeEnvironmentProvider([make_session()])

    assert isinstance(provider, EnvironmentProvider)
    assert not isinstance(make_session(), EnvironmentProvider)
    assert not isinstance(object(), EnvironmentProvider)


def test_local_task_environment_provider_satisfies_protocol() -> None:
    provider = LocalTaskEnvironmentProvider((), {})

    assert isinstance(provider, EnvironmentProvider)


def test_local_task_environment_opens_deterministic_isolated_sessions() -> None:
    tools = (make_tool("lookup"),)
    provider = LocalTaskEnvironmentProvider(
        tools,
        {"lookup": lambda arguments: {"value": arguments["value"]}},
    )
    first_task = make_task("task-1")
    equivalent_task = make_task("task-1")
    other_task = make_task("task-2", EnvironmentName.RETAIL)

    first = provider.open(first_task)
    equivalent = provider.open(equivalent_task)
    other = provider.open(other_task)

    assert first.task is first_task
    assert equivalent.task is equivalent_task
    assert other.task is other_task
    assert first.tools == equivalent.tools == other.tools == tools
    assert first.tools is not equivalent.tools
    assert first.tools[0] is not equivalent.tools[0]
    assert first.tool_executor is not equivalent.tool_executor
    assert equivalent.tool_executor is not other.tool_executor
    assert first.environment is EnvironmentName.AIRLINE
    assert other.environment is EnvironmentName.RETAIL


def test_local_task_environment_snapshots_tools_and_handlers() -> None:
    tool = make_tool("lookup")
    handlers = {"lookup": lambda arguments: "original"}
    provider = LocalTaskEnvironmentProvider((tool,), handlers)

    tool.description = "mutated"
    handlers["lookup"] = lambda arguments: "replacement"
    session = provider.open(make_task())
    records = session.tool_executor.execute(
        (
            ModelToolCall(
                call_id="call-1",
                tool_name="lookup",
                arguments_json="{}",
            ),
        )
    )

    assert session.tools[0].description == "Use lookup."
    assert records[0].result == "original"


@pytest.mark.parametrize(
    ("tools", "handlers"),
    [
        ([make_tool()], {"lookup": lambda arguments: "unused"}),
        (
            (make_tool("duplicate"), make_tool("duplicate")),
            {"duplicate": lambda arguments: "unused"},
        ),
    ],
)
def test_local_task_environment_rejects_invalid_tools(
    tools: object,
    handlers: dict[str, ToolHandler],
) -> None:
    with pytest.raises(ToolRegistrationError):
        LocalTaskEnvironmentProvider(
            cast(tuple[ToolDefinition, ...], tools),
            handlers,
        )


@pytest.mark.parametrize(
    "handlers",
    [
        {},
        {
            "lookup": lambda arguments: "unused",
            "extra": lambda arguments: "unused",
        },
    ],
)
def test_local_task_environment_requires_exact_handler_names(
    handlers: dict[str, ToolHandler],
) -> None:
    with pytest.raises(
        ToolRegistrationError,
        match="handlers must match configured tools",
    ):
        LocalTaskEnvironmentProvider(
            (make_tool("lookup"),),
            handlers,
        )


def test_local_task_environment_rejects_invalid_task_with_public_error() -> None:
    provider = LocalTaskEnvironmentProvider((), {})

    with pytest.raises(
        ExperimentOrchestrationError,
        match="requires a valid task",
    ):
        provider.open(cast(TaskDefinition, object()))


def test_local_task_environment_has_no_external_side_effects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    provider = LocalTaskEnvironmentProvider((), {})
    monkeypatch.chdir(tmp_path)
    before = tuple(tmp_path.iterdir())

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)

    session = provider.open(make_task())

    assert session.tools == ()
    assert session.tool_executor.execute(()) == ()
    assert tuple(tmp_path.iterdir()) == before


def test_fake_environment_returns_sessions_in_order_and_records_tasks() -> None:
    first_task = make_task("task-1")
    second_task = make_task("task-2", EnvironmentName.RETAIL)
    first_session = make_session(first_task)
    second_session = make_session(second_task)
    first_before = first_session.task.model_dump()
    second_before = second_session.task.model_dump()
    provider = FakeEnvironmentProvider([first_session, second_session])

    assert provider.remaining_session_count == 2
    assert provider.open(first_task) is first_session
    assert provider.remaining_session_count == 1
    assert provider.open(second_task) is second_session
    assert provider.remaining_session_count == 0
    assert provider.calls == [first_task, second_task]
    assert provider.calls[0] is first_task
    assert provider.calls[1] is second_task
    assert first_session.task.model_dump() == first_before
    assert second_session.task.model_dump() == second_before


def test_fake_environment_snapshots_only_external_session_list() -> None:
    task = make_task()
    session = make_session(task)
    sessions = [session]
    provider = FakeEnvironmentProvider(sessions)

    sessions.clear()
    sessions.append(make_session(make_task("later")))

    assert provider.remaining_session_count == 1
    assert provider.open(task) is session


def test_fake_environment_does_not_validate_task_session_match() -> None:
    requested_task = make_task("requested")
    configured_session = make_session(make_task("different"))
    provider = FakeEnvironmentProvider([configured_session])

    returned = provider.open(requested_task)

    assert returned is configured_session
    assert returned.task is not requested_task
    assert provider.calls[0] is requested_task


def test_fake_environment_fails_clearly_when_sessions_are_exhausted() -> None:
    task = make_task()
    provider = FakeEnvironmentProvider([])

    with pytest.raises(AssertionError, match="no sessions remaining"):
        provider.open(task)

    assert provider.calls == [task]
    assert provider.calls[0] is task
    assert provider.remaining_session_count == 0


def test_environment_boundaries_do_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    session = make_session(task)
    provider = FakeEnvironmentProvider([session])

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    assert provider.open(task) is session
