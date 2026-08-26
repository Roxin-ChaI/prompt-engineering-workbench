"""Task-scoped environment session and provider boundaries."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.exceptions import (
    ExperimentOrchestrationError,
    ToolRegistrationError,
)
from prompt_engineering_workbench.models import (
    EnvironmentName,
    TaskDefinition,
    ToolDefinition,
)
from prompt_engineering_workbench.tool_executor import (
    LocalToolExecutor,
    ToolExecutor,
    ToolHandler,
)

_TOOLS_ERROR = "Local task environment tools are invalid."
_HANDLERS_ERROR = "Local task environment handlers must match configured tools."
_TASK_ERROR = "Local task environment requires a valid task."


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


class LocalTaskEnvironmentProvider:
    """Open deterministic task sessions over an explicit local tool surface."""

    def __init__(
        self,
        tools: tuple[ToolDefinition, ...],
        handlers: Mapping[str, ToolHandler],
    ) -> None:
        if not isinstance(tools, tuple) or not all(
            isinstance(tool, ToolDefinition) for tool in tools
        ):
            raise ToolRegistrationError(_TOOLS_ERROR)

        tool_names = [tool.name for tool in tools]
        if len(tool_names) != len(set(tool_names)):
            raise ToolRegistrationError(_TOOLS_ERROR)

        try:
            handler_snapshot = dict(handlers)
        except Exception as error:
            raise ToolRegistrationError(_HANDLERS_ERROR) from error
        LocalToolExecutor(handler_snapshot)
        if set(handler_snapshot) != set(tool_names):
            raise ToolRegistrationError(_HANDLERS_ERROR)

        self._tools = tuple(tool.model_copy(deep=True) for tool in tools)
        self._handlers: Mapping[str, ToolHandler] = MappingProxyType(handler_snapshot)

    def open(self, task: TaskDefinition) -> EnvironmentSession:
        """Open one isolated local session for the supplied task."""
        if not isinstance(task, TaskDefinition):
            raise ExperimentOrchestrationError(_TASK_ERROR)

        return EnvironmentSession(
            task=task,
            tools=tuple(tool.model_copy(deep=True) for tool in self._tools),
            tool_executor=LocalToolExecutor(self._handlers),
        )
