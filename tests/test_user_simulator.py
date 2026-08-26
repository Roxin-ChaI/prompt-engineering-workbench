"""Offline tests for the synchronous user simulator boundary."""

import builtins
import os
import random
import socket
import subprocess
from typing import cast

import pytest

from prompt_engineering_workbench.exceptions import ExperimentOrchestrationError
from prompt_engineering_workbench.models import (
    ConversationMessage,
    EnvironmentName,
    MessageRole,
    TaskDefinition,
)
from prompt_engineering_workbench.user_simulator import (
    TaskInstructionUserSimulator,
    UserSimulator,
)
from tests.fakes.fake_user_simulator import FakeUserSimulator


class MissingStart:
    """Object with only the follow-up capability."""

    def respond(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> ConversationMessage | None:
        """Return no follow-up response."""
        return None


class MissingRespond:
    """Object with only the initial-message capability."""

    def start(self, task: TaskDefinition) -> ConversationMessage:
        """Return one initial message."""
        return make_user_message("initial")


def make_task(task_id: str = "task-1") -> TaskDefinition:
    """Build one immutable task."""
    return TaskDefinition(
        task_id=task_id,
        environment=EnvironmentName.RETAIL,
        instruction=f"Complete {task_id}.",
    )


def make_user_message(content: str) -> ConversationMessage:
    """Build one valid user message."""
    return ConversationMessage(role=MessageRole.USER, content=content)


def make_history() -> tuple[ConversationMessage, ...]:
    """Build one complete conversation history tuple."""
    return (
        ConversationMessage(role=MessageRole.SYSTEM, content="System."),
        ConversationMessage(role=MessageRole.USER, content="Initial."),
        ConversationMessage(role=MessageRole.ASSISTANT, content="Assistant."),
    )


def test_user_simulator_runtime_protocol_checks() -> None:
    simulator = FakeUserSimulator([make_user_message("initial")], [None])

    assert isinstance(simulator, UserSimulator)
    assert not isinstance(MissingStart(), UserSimulator)
    assert not isinstance(MissingRespond(), UserSimulator)
    assert not isinstance(object(), UserSimulator)


def test_task_instruction_user_simulator_satisfies_protocol() -> None:
    assert isinstance(TaskInstructionUserSimulator(), UserSimulator)


def test_task_instruction_user_simulator_returns_exact_task_instruction() -> None:
    simulator = TaskInstructionUserSimulator()
    first = make_task("task-1")
    equivalent = make_task("task-1")
    other = make_task("task-2")

    first_message = simulator.start(first)
    equivalent_message = simulator.start(equivalent)
    other_message = simulator.start(other)

    assert first_message == equivalent_message
    assert first_message is not equivalent_message
    assert first_message.role is MessageRole.USER
    assert first_message.content == first.instruction
    assert other_message.content == other.instruction


def test_task_instruction_user_simulator_ends_after_valid_assistant_turn() -> None:
    simulator = TaskInstructionUserSimulator()
    history = make_history()
    before = tuple(message.model_dump() for message in history)

    assert simulator.respond(history) is None
    assert tuple(message.model_dump() for message in history) == before


def test_task_instruction_user_simulator_rejects_invalid_task() -> None:
    simulator = TaskInstructionUserSimulator()

    with pytest.raises(
        ExperimentOrchestrationError,
        match="requires a valid task",
    ):
        simulator.start(cast(TaskDefinition, object()))


@pytest.mark.parametrize(
    "messages",
    [
        (),
        [ConversationMessage(role=MessageRole.ASSISTANT, content="Assistant.")],
        (ConversationMessage(role=MessageRole.USER, content="User."),),
    ],
)
def test_task_instruction_user_simulator_rejects_invalid_state(
    messages: object,
) -> None:
    simulator = TaskInstructionUserSimulator()

    with pytest.raises(
        ExperimentOrchestrationError,
        match="invalid conversation state",
    ):
        simulator.respond(cast(tuple[ConversationMessage, ...], messages))


def test_task_instruction_user_simulator_has_no_external_side_effects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    simulator = TaskInstructionUserSimulator()
    task = make_task()
    history = make_history()
    monkeypatch.chdir(tmp_path)
    before = tuple(tmp_path.iterdir())

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)

    assert simulator.start(task).content == task.instruction
    assert simulator.respond(history) is None
    assert tuple(tmp_path.iterdir()) == before


def test_task_instruction_user_simulator_does_not_modify_global_random_state() -> None:
    state_before = random.getstate()
    simulator = TaskInstructionUserSimulator()

    simulator.start(make_task())
    simulator.respond(make_history())

    assert random.getstate() == state_before


def test_fake_start_returns_messages_in_order_and_records_original_tasks() -> None:
    first_task = make_task("task-1")
    second_task = make_task("task-2")
    first_task_before = first_task.model_dump()
    second_task_before = second_task.model_dump()
    first_message = make_user_message("first")
    second_message = make_user_message("second")
    first_message_before = first_message.model_dump()
    second_message_before = second_message.model_dump()
    simulator = FakeUserSimulator(
        [first_message, second_message],
        [],
    )

    assert simulator.remaining_initial_message_count == 2
    assert simulator.start(first_task) is first_message
    assert simulator.remaining_initial_message_count == 1
    assert simulator.start(second_task) is second_message
    assert simulator.remaining_initial_message_count == 0
    assert simulator.start_calls == [first_task, second_task]
    assert simulator.start_calls[0] is first_task
    assert simulator.start_calls[1] is second_task
    assert first_task.model_dump() == first_task_before
    assert second_task.model_dump() == second_task_before
    assert first_message.model_dump() == first_message_before
    assert second_message.model_dump() == second_message_before


def test_fake_start_fails_clearly_when_messages_are_exhausted() -> None:
    task = make_task()
    simulator = FakeUserSimulator([], [])

    with pytest.raises(AssertionError, match="no initial messages remaining"):
        simulator.start(task)

    assert simulator.start_calls == [task]
    assert simulator.start_calls[0] is task
    assert simulator.remaining_initial_message_count == 0


def test_fake_respond_returns_messages_and_none_in_order() -> None:
    first_history = make_history()
    second_history = (*first_history, make_user_message("continued"))
    response = make_user_message("follow-up")
    response_before = response.model_dump()
    simulator = FakeUserSimulator([], [response, None])

    assert simulator.remaining_response_count == 2
    assert simulator.respond(first_history) is response
    assert simulator.remaining_response_count == 1
    assert simulator.respond(second_history) is None
    assert simulator.remaining_response_count == 0
    assert simulator.response_calls == [first_history, second_history]
    assert simulator.response_calls[0] is first_history
    assert simulator.response_calls[1] is second_history
    assert response.model_dump() == response_before


def test_fake_respond_does_not_modify_or_append_to_history() -> None:
    history = make_history()
    history_before = tuple(message.model_dump() for message in history)
    response = make_user_message("new user response")
    simulator = FakeUserSimulator([], [response])

    returned = simulator.respond(history)

    assert returned is response
    assert simulator.response_calls[0] is history
    assert len(history) == 3
    assert response not in history
    assert tuple(message.model_dump() for message in history) == history_before


def test_fake_respond_fails_clearly_when_responses_are_exhausted() -> None:
    history = make_history()
    simulator = FakeUserSimulator([], [])

    with pytest.raises(AssertionError, match="no responses remaining"):
        simulator.respond(history)

    assert simulator.response_calls == [history]
    assert simulator.response_calls[0] is history
    assert simulator.remaining_response_count == 0


def test_fake_snapshots_external_queue_lists_but_not_message_objects() -> None:
    initial = make_user_message("initial")
    response = make_user_message("response")
    initial_messages = [initial]
    responses: list[ConversationMessage | None] = [response]
    simulator = FakeUserSimulator(initial_messages, responses)

    initial_messages.clear()
    initial_messages.append(make_user_message("later initial"))
    responses.clear()
    responses.append(None)

    assert simulator.remaining_initial_message_count == 1
    assert simulator.remaining_response_count == 1
    assert simulator.start(make_task()) is initial
    assert simulator.respond(make_history()) is response


def test_fake_allows_invalid_roles_for_later_contract_validation() -> None:
    task = make_task()
    history = make_history()
    invalid_initial = ConversationMessage(
        role=MessageRole.ASSISTANT,
        content="invalid initial role",
    )
    invalid_response = ConversationMessage(
        role=MessageRole.SYSTEM,
        content="invalid response role",
    )
    simulator = FakeUserSimulator(
        [invalid_initial],
        [invalid_response],
    )

    assert simulator.start(task) is invalid_initial
    assert simulator.respond(history) is invalid_response
    assert invalid_initial.role is MessageRole.ASSISTANT
    assert invalid_response.role is MessageRole.SYSTEM


def test_user_simulator_surface_is_limited_to_message_generation() -> None:
    simulator = FakeUserSimulator([make_user_message("initial")], [None])

    assert not hasattr(simulator, "reset")
    assert not hasattr(simulator, "close")
    assert not hasattr(simulator, "reward")
    assert not hasattr(simulator, "completed")
    assert not hasattr(simulator, "execute")
    assert not hasattr(simulator, "run")


def test_user_simulator_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = make_task()
    history = make_history()
    initial = make_user_message("initial")
    response = make_user_message("response")
    simulator = FakeUserSimulator([initial], [response])

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    assert simulator.start(task) is initial
    assert simulator.respond(history) is response


def test_user_simulator_does_not_modify_global_random_state() -> None:
    state_before = random.getstate()
    simulator = FakeUserSimulator([make_user_message("initial")], [None])

    simulator.start(make_task())
    simulator.respond(make_history())

    assert random.getstate() == state_before
