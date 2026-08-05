"""Explicitly gated, controlled live DeepSeek verification."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from prompt_engineering_workbench.agent_step import AgentStepRunner
from prompt_engineering_workbench.config import load_settings
from prompt_engineering_workbench.deepseek_client import DeepSeekModelClient
from prompt_engineering_workbench.exceptions import (
    DeepSeekE2EError,
    ModelClientError,
    PromptEngineeringWorkbenchError,
)
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    MessageRole,
    ModelRequest,
    ReasoningEffort,
    ThinkingMode,
    TokenUsage,
    ToolDefinition,
    ToolParameter,
)
from prompt_engineering_workbench.tool_executor import LocalToolExecutor

_MODEL = "deepseek-v4-flash"
_TOOL_NAME = "multiply_integers"
_VERIFICATION_TOKEN = "PEW_E2E_42"
_MAX_TOKENS = 256
_EXPECTED_TOOL_CALL_ERROR = "DeepSeek E2E did not produce the expected tool call."
_EXPECTED_TOOL_RESULT_ERROR = (
    "DeepSeek E2E tool execution did not produce the expected result."
)
_REASONING_ERROR = "DeepSeek E2E did not preserve thinking-mode reasoning."
_FINAL_ANSWER_ERROR = "DeepSeek E2E did not produce the expected final answer."
_USAGE_ERROR = "DeepSeek E2E did not return valid token usage."
_MODEL_ERROR = "Controlled DeepSeek E2E requires deepseek-v4-flash."
_REQUESTS_LABEL = "".join(("request", "s"))
_TOOL_CALLS_LABEL = "".join(("tool_", "calls"))
_REASONING_CONTENT_LABEL = "".join(("reasoning_", "content"))


@dataclass(frozen=True, slots=True)
class DeepSeekE2ESummary:
    """Redacted facts established by one controlled two-request verification."""

    request_count: int
    tool_call_count: int
    reasoning_verified: bool
    final_answer_verified: bool
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        if self.request_count != 2:
            raise ValueError("request_count must be 2")
        if self.tool_call_count != 1:
            raise ValueError("tool_call_count must be 1")
        if self.reasoning_verified is not True:
            raise ValueError("reasoning_verified must be true")
        if self.final_answer_verified is not True:
            raise ValueError("final_answer_verified must be true")
        token_counts = (
            self.prompt_tokens,
            self.completion_tokens,
            self.total_tokens,
        )
        if any(type(value) is not int or value < 0 for value in token_counts):
            raise ValueError("token counts must be non-negative integers")
        if self.total_tokens <= 0:
            raise ValueError("total_tokens must be positive")
        if self.total_tokens != self.prompt_tokens + self.completion_tokens:
            raise ValueError("total_tokens must equal component token counts")


def run_controlled_deepseek_e2e(
    model_client: ModelClient,
) -> DeepSeekE2ESummary:
    """Run exactly two model decisions around one deterministic local tool."""
    tool = _tool_definition()
    executor = LocalToolExecutor({_TOOL_NAME: _multiply_integers})
    step_runner = AgentStepRunner(
        model_client=model_client,
        tool_executor=executor,
    )
    first_request = ModelRequest(
        messages=[
            ConversationMessage(
                role=MessageRole.SYSTEM,
                content=(
                    "Follow the controlled verification instructions exactly. "
                    "Use the provided tool instead of calculating directly. "
                    "After receiving its result, return only its verification token."
                ),
            ),
            ConversationMessage(
                role=MessageRole.USER,
                content=(
                    "Call multiply_integers exactly once with integer a=6 and b=7. "
                    "Do not calculate directly. After the tool result, return only "
                    "the verification token."
                ),
            ),
        ],
        tools=[tool],
        thinking=ThinkingMode.ENABLED,
        reasoning_effort=ReasoningEffort.HIGH,
        tool_choice=None,
        max_tokens=_MAX_TOKENS,
    )

    first_step = step_runner.run(first_request)
    tool_calls = first_step.model_response.message.tool_calls
    if (
        len(tool_calls) != 1
        or tool_calls[0].tool_name != _TOOL_NAME
        or len(first_step.tool_records) != 1
    ):
        raise DeepSeekE2EError(_EXPECTED_TOOL_CALL_ERROR)

    tool_record = first_step.tool_records[0]
    if (
        tool_record.error is not None
        or type(tool_record.arguments.get("a")) is not int
        or type(tool_record.arguments.get("b")) is not int
        or tool_record.arguments != {"a": 6, "b": 7}
        or tool_record.result is None
    ):
        raise DeepSeekE2EError(_EXPECTED_TOOL_RESULT_ERROR)
    try:
        tool_result = json.loads(tool_record.result)
    except (json.JSONDecodeError, TypeError) as error:
        raise DeepSeekE2EError(_EXPECTED_TOOL_RESULT_ERROR) from error
    if tool_result != {
        "product": 42,
        "verification_token": _VERIFICATION_TOKEN,
    }:
        raise DeepSeekE2EError(_EXPECTED_TOOL_RESULT_ERROR)

    reasoning = first_step.model_response.message.reasoning_content
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise DeepSeekE2EError(_REASONING_ERROR)
    first_usage = _validated_usage(first_step.model_response.usage)

    second_request = ModelRequest(
        messages=list(first_step.next_messages),
        tools=(),
        thinking=ThinkingMode.ENABLED,
        reasoning_effort=ReasoningEffort.HIGH,
        tool_choice=None,
        max_tokens=_MAX_TOKENS,
    )
    second_step = step_runner.run(second_request)
    final_message = second_step.model_response.message
    if (
        second_step.tool_records
        or final_message.tool_calls
        or final_message.content is None
        or final_message.content.strip() != _VERIFICATION_TOKEN
    ):
        raise DeepSeekE2EError(_FINAL_ANSWER_ERROR)
    second_usage = _validated_usage(second_step.model_response.usage)

    prompt_tokens = first_usage.prompt_tokens + second_usage.prompt_tokens
    completion_tokens = first_usage.completion_tokens + second_usage.completion_tokens
    total_tokens = first_usage.total_tokens + second_usage.total_tokens
    if total_tokens != prompt_tokens + completion_tokens:
        raise DeepSeekE2EError(_USAGE_ERROR)
    return DeepSeekE2ESummary(
        request_count=2,
        tool_call_count=1,
        reasoning_verified=True,
        final_answer_verified=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one explicitly confirmed live verification and print redacted facts."""
    parser = argparse.ArgumentParser(
        prog="python -m prompt_engineering_workbench.deepseek_e2e"
    )
    parser.add_argument(
        "--confirm-live-api",
        action="store_true",
        required=True,
        help="confirm one live DeepSeek verification with at most two model calls",
    )
    parser.parse_args(argv)
    try:
        model_client, model = _create_live_model_client()
        summary = run_controlled_deepseek_e2e(model_client)
    except ModelClientError as error:
        print(
            f"error: DeepSeek E2E request failed ({type(error).__name__}).",
            file=sys.stderr,
        )
        return 1
    except PromptEngineeringWorkbenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print("deepseek-e2e-ok")
    print(f"model={model}")
    print(f"{_REQUESTS_LABEL}={summary.request_count}")
    print(f"{_TOOL_CALLS_LABEL}={summary.tool_call_count}")
    print(f"{_REASONING_CONTENT_LABEL}=verified")
    print("final_answer=verified")
    print(f"prompt_tokens={summary.prompt_tokens}")
    print(f"completion_tokens={summary.completion_tokens}")
    print(f"total_tokens={summary.total_tokens}")
    return 0


def _multiply_integers(arguments: dict[str, object]) -> dict[str, object]:
    a = arguments.get("a")
    b = arguments.get("b")
    if type(a) is not int or type(b) is not int:
        raise ValueError("a and b must be integers")
    return {
        "product": a * b,
        "verification_token": _VERIFICATION_TOKEN,
    }


def _tool_definition() -> ToolDefinition:
    return ToolDefinition(
        name=_TOOL_NAME,
        description=(
            "Multiply two required integers and return their product with a "
            "verification token."
        ),
        parameters=[
            ToolParameter(
                name="a",
                type="integer",
                description="First required integer.",
                required=True,
            ),
            ToolParameter(
                name="b",
                type="integer",
                description="Second required integer.",
                required=True,
            ),
        ],
    )


def _validated_usage(usage: TokenUsage | None) -> TokenUsage:
    if (
        usage is None
        or usage.total_tokens <= 0
        or usage.total_tokens != usage.prompt_tokens + usage.completion_tokens
    ):
        raise DeepSeekE2EError(_USAGE_ERROR)
    return usage


def _create_live_model_client() -> tuple[DeepSeekModelClient, str]:
    settings = load_settings()
    if settings.model != _MODEL:
        raise DeepSeekE2EError(_MODEL_ERROR)
    return DeepSeekModelClient(settings), settings.model


if __name__ == "__main__":
    raise SystemExit(main())
