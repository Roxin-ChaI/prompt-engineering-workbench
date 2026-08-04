"""Synchronous user simulation boundary."""

from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.models import (
    ConversationMessage,
    TaskDefinition,
)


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
