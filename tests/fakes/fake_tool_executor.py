"""Deterministic provider-neutral fake tool executor."""

from prompt_engineering_workbench.exceptions import ToolExecutorError
from prompt_engineering_workbench.models import ModelToolCall, ToolCallRecord


class FakeToolExecutor:
    """Return configured records while preserving original tool-call inputs."""

    def __init__(
        self,
        responses: list[tuple[ToolCallRecord, ...]],
        *,
        error: ToolExecutorError | None = None,
    ) -> None:
        self._responses = list(responses)
        self._error = error
        self.calls: list[tuple[ModelToolCall, ...]] = []

    @property
    def remaining_response_count(self) -> int:
        """Return the number of configured response tuples not yet returned."""
        return len(self._responses)

    def execute(
        self,
        tool_calls: tuple[ModelToolCall, ...],
    ) -> tuple[ToolCallRecord, ...]:
        """Record the original tuple and return or raise the next outcome."""
        self.calls.append(tool_calls)
        if self._error is not None:
            raise self._error
        if not self._responses:
            raise AssertionError("FakeToolExecutor has no responses remaining.")
        return self._responses.pop(0)
