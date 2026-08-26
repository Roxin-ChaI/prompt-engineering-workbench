"""Synchronous user simulation boundary."""

from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.exceptions import ExperimentOrchestrationError
from prompt_engineering_workbench.models import (
    ConversationMessage,
    MessageRole,
    TaskDefinition,
)

_TASK_ERROR = "Task instruction user simulation requires a valid task."
_STATE_ERROR = "Task instruction user simulation received invalid conversation state."


@runtime_checkable
class UserSimulator(Protocol):
    """Provide initial and follow-up user messages for one task."""

    def start(self, task: TaskDefinition) -> ConversationMessage:
        """Return the initial user message for task."""
        ...

    def respond(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> ConversationMessage | None:
        """Return a follow-up user message or signal no further response."""
        ...


class TaskInstructionUserSimulator:
    """Run one deterministic user turn directly from the task instruction."""

    def start(self, task: TaskDefinition) -> ConversationMessage:
        """Return the task instruction as the initial user message."""
        if not isinstance(task, TaskDefinition):
            raise ExperimentOrchestrationError(_TASK_ERROR)
        return ConversationMessage(
            role=MessageRole.USER,
            content=task.instruction,
        )

    def respond(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> None:
        """Validate the completed assistant turn and end the interaction."""
        if (
            not isinstance(messages, tuple)
            or not messages
            or not all(isinstance(message, ConversationMessage) for message in messages)
            or messages[-1].role is not MessageRole.ASSISTANT
        ):
            raise ExperimentOrchestrationError(_STATE_ERROR)
        return None
