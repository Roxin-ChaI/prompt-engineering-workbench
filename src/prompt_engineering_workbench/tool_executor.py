"""Provider-neutral synchronous tool execution boundary."""

import copy
import json
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from prompt_engineering_workbench.exceptions import ToolRegistrationError
from prompt_engineering_workbench.models import ModelToolCall, ToolCallRecord

type ToolArguments = dict[str, object]
type ToolHandler = Callable[[ToolArguments], object]


@runtime_checkable
class ToolExecutor(Protocol):
    """Synchronous execution capability for structured model tool calls."""

    def execute(
        self,
        tool_calls: tuple[ModelToolCall, ...],
    ) -> tuple[ToolCallRecord, ...]:
        """Execute tool calls in order and return one record for each call."""
        ...


class LocalToolExecutor:
    """Execute model tool calls against a fixed local handler snapshot."""

    def __init__(
        self,
        handlers: Mapping[str, ToolHandler],
    ) -> None:
        snapshot: dict[str, ToolHandler] = {}
        for tool_name, handler in handlers.items():
            if not isinstance(tool_name, str):
                raise ToolRegistrationError("Tool name must be a string.")
            if not tool_name.strip():
                raise ToolRegistrationError("Tool name must not be empty.")
            if tool_name != tool_name.strip():
                raise ToolRegistrationError(
                    f"Tool name must not contain surrounding whitespace: {tool_name!r}."
                )
            if not callable(handler):
                raise ToolRegistrationError(
                    f"Tool handler for {tool_name!r} must be callable."
                )
            snapshot[tool_name] = handler

        self._handlers: Mapping[str, ToolHandler] = MappingProxyType(snapshot)

    def execute(
        self,
        tool_calls: tuple[ModelToolCall, ...],
    ) -> tuple[ToolCallRecord, ...]:
        """Execute tool calls sequentially without aborting on ordinary failures."""
        return tuple(self._execute_one(tool_call) for tool_call in tool_calls)

    def _execute_one(self, tool_call: ModelToolCall) -> ToolCallRecord:
        try:
            parsed: object = json.loads(tool_call.arguments_json)
        except json.JSONDecodeError:
            return ToolCallRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                arguments={},
                error="Invalid tool arguments JSON.",
            )

        if not isinstance(parsed, dict):
            return ToolCallRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                arguments={},
                error="Tool arguments must be a JSON object.",
            )

        arguments: ToolArguments = {
            key: value for key, value in parsed.items() if isinstance(key, str)
        }
        record_arguments = copy.deepcopy(arguments)
        handler = self._handlers.get(tool_call.tool_name)
        if handler is None:
            return ToolCallRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                arguments=record_arguments,
                error=f"Unknown tool: {tool_call.tool_name}.",
            )

        handler_arguments = copy.deepcopy(arguments)
        try:
            value = handler(handler_arguments)
        except Exception as exc:
            return ToolCallRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                arguments=record_arguments,
                error=f"Tool execution failed: {type(exc).__name__}.",
            )

        if isinstance(value, str):
            if not value.strip():
                return ToolCallRecord(
                    call_id=tool_call.call_id,
                    tool_name=tool_call.tool_name,
                    arguments=record_arguments,
                    error="Tool returned an empty result.",
                )
            return ToolCallRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                arguments=record_arguments,
                result=value,
            )

        try:
            result = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except Exception:
            return ToolCallRecord(
                call_id=tool_call.call_id,
                tool_name=tool_call.tool_name,
                arguments=record_arguments,
                error="Tool result is not JSON serializable.",
            )

        return ToolCallRecord(
            call_id=tool_call.call_id,
            tool_name=tool_call.tool_name,
            arguments=record_arguments,
            result=result,
        )
