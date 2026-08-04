"""Deterministic user simulator fake."""

from prompt_engineering_workbench.models import (
    ConversationMessage,
    TaskDefinition,
)


class FakeUserSimulator:
    """Return configured user messages while recording original inputs."""

    def __init__(
        self,
        initial_messages: list[ConversationMessage],
        responses: list[ConversationMessage | None],
    ) -> None:
        self._initial_messages = list(initial_messages)
        self._responses = list(responses)
        self.start_calls: list[TaskDefinition] = []
        self.response_calls: list[tuple[ConversationMessage, ...]] = []

    @property
    def remaining_initial_message_count(self) -> int:
        """Return the number of configured initial messages remaining."""
        return len(self._initial_messages)

    @property
    def remaining_response_count(self) -> int:
        """Return the number of configured follow-up responses remaining."""
        return len(self._responses)

    def start(self, task: TaskDefinition) -> ConversationMessage:
        """Record task and return the next configured initial message."""
        self.start_calls.append(task)
        if not self._initial_messages:
            raise AssertionError("FakeUserSimulator has no initial messages remaining.")
        return self._initial_messages.pop(0)

    def respond(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> ConversationMessage | None:
        """Record messages and return the next configured response."""
        self.response_calls.append(messages)
        if not self._responses:
            raise AssertionError("FakeUserSimulator has no responses remaining.")
        return self._responses.pop(0)
