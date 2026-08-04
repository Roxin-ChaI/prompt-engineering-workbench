"""Bounded multi-step agent execution and in-memory trajectory assembly."""

from dataclasses import dataclass
from enum import StrEnum

from prompt_engineering_workbench.agent_step import AgentStepResult, AgentStepRunner
from prompt_engineering_workbench.exceptions import AgentLoopError
from prompt_engineering_workbench.models import (
    ConversationMessage,
    ModelRequest,
    ModelResponse,
    TrajectoryStep,
)

_INVALID_MAX_STEPS_ERROR = "max_steps must be a positive integer."


class AgentTerminationReason(StrEnum):
    """Reasons a bounded agent loop can stop."""

    FINAL_RESPONSE = "final_response"
    MAX_STEPS = "max_steps"


@dataclass(frozen=True, slots=True)
class AgentLoopResult:
    """Results and trajectory produced by a bounded agent loop."""

    steps: tuple[AgentStepResult, ...]
    trajectory: tuple[TrajectoryStep, ...]
    final_messages: tuple[ConversationMessage, ...]
    termination_reason: AgentTerminationReason

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("steps must not be empty")
        if len(self.trajectory) != len(self.steps):
            raise ValueError("trajectory length must match steps")

    @property
    def completed(self) -> bool:
        """Return whether the loop naturally reached a final response."""
        return self.termination_reason is AgentTerminationReason.FINAL_RESPONSE

    @property
    def step_count(self) -> int:
        """Return the number of model decision steps performed."""
        return len(self.steps)

    @property
    def final_model_response(self) -> ModelResponse:
        """Return the final step's original model response."""
        return self.steps[-1].model_response


class AgentLoopRunner:
    """Run injected single-step execution until completion or a step limit."""

    def __init__(self, step_runner: AgentStepRunner) -> None:
        self._step_runner = step_runner

    def run(
        self,
        request: ModelRequest,
        *,
        max_steps: int,
    ) -> AgentLoopResult:
        """Run at most max_steps model decisions and assemble their trajectory."""
        if type(max_steps) is not int or max_steps <= 0:
            raise AgentLoopError(_INVALID_MAX_STEPS_ERROR)

        current_request = request
        steps: list[AgentStepResult] = []
        trajectory: list[TrajectoryStep] = []

        for step_index in range(max_steps):
            step_result = self._step_runner.run(current_request)
            steps.append(step_result)
            trajectory.append(
                TrajectoryStep(
                    step_index=step_index,
                    messages=list(step_result.appended_messages),
                    tool_calls=list(step_result.tool_records),
                )
            )

            if not step_result.has_tool_calls:
                termination_reason = AgentTerminationReason.FINAL_RESPONSE
                break
            if step_index + 1 == max_steps:
                termination_reason = AgentTerminationReason.MAX_STEPS
                break

            current_request = _next_request(
                current_request,
                step_result.next_messages,
            )

        return AgentLoopResult(
            steps=tuple(steps),
            trajectory=tuple(trajectory),
            final_messages=step_result.next_messages,
            termination_reason=termination_reason,
        )


def _next_request(
    current_request: ModelRequest,
    next_messages: tuple[ConversationMessage, ...],
) -> ModelRequest:
    """Construct the next validated request while preserving all options."""
    return ModelRequest(
        messages=list(next_messages),
        tools=current_request.tools,
        thinking=current_request.thinking,
        reasoning_effort=current_request.reasoning_effort,
        tool_choice=current_request.tool_choice,
        max_tokens=current_request.max_tokens,
    )
