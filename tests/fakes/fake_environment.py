"""Deterministic environment provider fake."""

from prompt_engineering_workbench.environment import EnvironmentSession
from prompt_engineering_workbench.models import TaskDefinition


class FakeEnvironmentProvider:
    """Return configured sessions while recording original tasks."""

    def __init__(self, sessions: list[EnvironmentSession]) -> None:
        self._sessions = list(sessions)
        self.calls: list[TaskDefinition] = []

    @property
    def remaining_session_count(self) -> int:
        """Return the number of configured sessions not yet returned."""
        return len(self._sessions)

    def open(
        self,
        task: TaskDefinition,
    ) -> EnvironmentSession:
        """Record task and return the next configured session."""
        self.calls.append(task)
        if not self._sessions:
            raise AssertionError("FakeEnvironmentProvider has no sessions remaining.")
        return self._sessions.pop(0)
