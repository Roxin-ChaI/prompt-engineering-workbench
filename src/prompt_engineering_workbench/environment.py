"""Task-scoped environment session and provider boundaries."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.models import (
    EnvironmentName,
    TaskDefinition,
    ToolDefinition,
)
from prompt_engineering_workbench.tool_executor import ToolExecutor


@dataclass(frozen=True, slots=True)
class EnvironmentSession:
    """Immutable dependencies opened for one task."""

    task: TaskDefinition
    tools: tuple[ToolDefinition, ...]
    tool_executor: ToolExecutor

    def __post_init__(self) -> None:
        if not isinstance(self.task, TaskDefinition):
            raise TypeError("task must be a TaskDefinition.")
        if not isinstance(self.tools, tuple) or not all(
            isinstance(tool, ToolDefinition) for tool in self.tools
        ):
            raise TypeError("tools must be a tuple of ToolDefinition objects.")
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("Environment tools must have unique names.")
        if not isinstance(self.tool_executor, ToolExecutor):
            raise TypeError("tool_executor must satisfy ToolExecutor.")

    @property
    def task_id(self) -> str:
        """Return the session task identifier."""
        return self.task.task_id

    @property
    def environment(self) -> EnvironmentName:
        """Return the task's environment name."""
        return self.task.environment


@runtime_checkable
class EnvironmentProvider(Protocol):
    """Open one environment session for a task."""

    def open(
        self,
        task: TaskDefinition,
    ) -> EnvironmentSession:
        """Return the environment session configured for task."""
        ...
