"""Single-task experiment orchestration across injected boundaries."""

from dataclasses import dataclass
from enum import StrEnum

from prompt_engineering_workbench.ablation import apply_ablation
from prompt_engineering_workbench.agent_loop import (
    AgentLoopResult,
    AgentLoopRunner,
    AgentTerminationReason,
)
from prompt_engineering_workbench.agent_step import AgentStepRunner
from prompt_engineering_workbench.environment import (
    EnvironmentProvider,
    EnvironmentSession,
)
from prompt_engineering_workbench.exceptions import ExperimentOrchestrationError
from prompt_engineering_workbench.model_client import ModelClient
from prompt_engineering_workbench.models import (
    ConversationMessage,
    ExperimentConfig,
    ExperimentVariant,
    MessageRole,
    ModelRequest,
    ModelResponse,
    PromptBundle,
    TaskDefinition,
    TrajectoryStep,
)
from prompt_engineering_workbench.user_simulator import UserSimulator

_TASK_ID_ERROR = "Single-task experiment requires exactly one matching task ID."
_ENVIRONMENT_ERROR = "Experiment environment does not match task environment."
_CONCURRENCY_ERROR = "Single-task experiment requires concurrency=1."
_SESSION_TASK_ERROR = "Environment provider returned a session for a different task."
_TOOLS_ERROR = "Environment tools do not match the prompt bundle."
_USER_MESSAGE_ERROR = "User simulator must return a user message."


class SingleTaskTerminationReason(StrEnum):
    """Reasons a single-task interaction can stop."""

    USER_DONE = "user_done"
    MAX_STEPS = "max_steps"


@dataclass(frozen=True, slots=True)
class SingleTaskExperimentResult:
    """In-memory result of one configured task interaction."""

    experiment_id: str
    task: TaskDefinition
    variant: ExperimentVariant
    applied_prompt: PromptBundle
    agent_runs: tuple[AgentLoopResult, ...]
    trajectory: tuple[TrajectoryStep, ...]
    final_messages: tuple[ConversationMessage, ...]
    termination_reason: SingleTaskTerminationReason

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must not be blank")
        if not self.agent_runs:
            raise ValueError("agent_runs must not be empty")
        if not self.trajectory:
            raise ValueError("trajectory must not be empty")
        if len(self.trajectory) != sum(
            agent_run.step_count for agent_run in self.agent_runs
        ):
            raise ValueError("trajectory length must match total agent steps")
        if not self.final_messages:
            raise ValueError("final_messages must not be empty")

    @property
    def completed(self) -> bool:
        """Return whether the simulated user ended the interaction."""
        return self.termination_reason is SingleTaskTerminationReason.USER_DONE

    @property
    def step_count(self) -> int:
        """Return the total number of agent steps performed."""
        return len(self.trajectory)

    @property
    def final_model_response(self) -> ModelResponse:
        """Return the final run's original model response."""
        return self.agent_runs[-1].final_model_response


class SingleTaskExperimentRunner:
    """Orchestrate one task across prompt, environment, user, and agent boundaries."""

    def __init__(
        self,
        model_client: ModelClient,
        environment_provider: EnvironmentProvider,
        user_simulator: UserSimulator,
    ) -> None:
        self._model_client = model_client
        self._environment_provider = environment_provider
        self._user_simulator = user_simulator

    def run(
        self,
        config: ExperimentConfig,
        task: TaskDefinition,
        prompt_bundle: PromptBundle,
    ) -> SingleTaskExperimentResult:
        """Run one bounded task interaction entirely through injected boundaries."""
        _validate_config(config, task)
        session = self._environment_provider.open(task)
        _validate_session(session, config, task, prompt_bundle)

        applied_prompt = apply_ablation(
            prompt_bundle,
            config.variant,
            seed=config.seed,
        )
        initial_user_message = self._user_simulator.start(task)
        _validate_user_message(initial_user_message)

        system_message = _build_system_message(applied_prompt)
        current_request = ModelRequest(
            messages=[system_message, initial_user_message],
            tools=list(applied_prompt.tools),
        )
        step_runner = AgentStepRunner(
            model_client=self._model_client,
            tool_executor=session.tool_executor,
        )
        loop_runner = AgentLoopRunner(step_runner)

        remaining_steps = config.max_steps
        agent_runs: list[AgentLoopResult] = []
        trajectory: list[TrajectoryStep] = []

        for _ in range(config.max_steps):
            loop_result = loop_runner.run(
                current_request,
                max_steps=remaining_steps,
            )
            agent_runs.append(loop_result)
            _extend_trajectory(trajectory, loop_result)
            remaining_steps -= loop_result.step_count

            if loop_result.termination_reason is AgentTerminationReason.MAX_STEPS:
                termination_reason = SingleTaskTerminationReason.MAX_STEPS
                final_messages = loop_result.final_messages
                break

            user_message = self._user_simulator.respond(loop_result.final_messages)
            if user_message is None:
                termination_reason = SingleTaskTerminationReason.USER_DONE
                final_messages = loop_result.final_messages
                break

            _validate_user_message(user_message)
            continued_messages = (*loop_result.final_messages, user_message)
            if remaining_steps == 0:
                termination_reason = SingleTaskTerminationReason.MAX_STEPS
                final_messages = continued_messages
                break

            current_request = _next_request(
                current_request,
                continued_messages,
            )

        return SingleTaskExperimentResult(
            experiment_id=config.experiment_id,
            task=task,
            variant=config.variant,
            applied_prompt=applied_prompt,
            agent_runs=tuple(agent_runs),
            trajectory=tuple(trajectory),
            final_messages=final_messages,
            termination_reason=termination_reason,
        )


def _validate_config(
    config: ExperimentConfig,
    task: TaskDefinition,
) -> None:
    if len(config.task_ids) != 1 or config.task_ids[0] != task.task_id:
        raise ExperimentOrchestrationError(_TASK_ID_ERROR)
    if config.environment is not task.environment:
        raise ExperimentOrchestrationError(_ENVIRONMENT_ERROR)
    if config.concurrency != 1:
        raise ExperimentOrchestrationError(_CONCURRENCY_ERROR)


def _validate_session(
    session: EnvironmentSession,
    config: ExperimentConfig,
    task: TaskDefinition,
    prompt_bundle: PromptBundle,
) -> None:
    if session.task is not task:
        raise ExperimentOrchestrationError(_SESSION_TASK_ERROR)
    if session.environment is not config.environment:
        raise ExperimentOrchestrationError(_ENVIRONMENT_ERROR)
    if session.tools != prompt_bundle.tools:
        raise ExperimentOrchestrationError(_TOOLS_ERROR)


def _validate_user_message(message: ConversationMessage) -> None:
    if message.role is not MessageRole.USER:
        raise ExperimentOrchestrationError(_USER_MESSAGE_ERROR)


def _build_system_message(prompt_bundle: PromptBundle) -> ConversationMessage:
    rendered_rules = "\n".join(
        f'<rule index="{index}">\n{rule}\n</rule>'
        for index, rule in enumerate(prompt_bundle.wiki_rules, start=1)
    )
    content = (
        "<system_prompt>\n"
        f"{prompt_bundle.system_prompt}\n"
        "</system_prompt>\n\n"
        "<wiki_rules>\n"
        f"{rendered_rules}\n"
        "</wiki_rules>"
    )
    return ConversationMessage(
        role=MessageRole.SYSTEM,
        content=content,
    )


def _extend_trajectory(
    trajectory: list[TrajectoryStep],
    loop_result: AgentLoopResult,
) -> None:
    for step in loop_result.trajectory:
        trajectory.append(
            TrajectoryStep(
                step_index=len(trajectory),
                messages=list(step.messages),
                tool_calls=list(step.tool_calls),
            )
        )


def _next_request(
    current_request: ModelRequest,
    messages: tuple[ConversationMessage, ...],
) -> ModelRequest:
    return ModelRequest(
        messages=list(messages),
        tools=current_request.tools,
        thinking=current_request.thinking,
        reasoning_effort=current_request.reasoning_effort,
        tool_choice=current_request.tool_choice,
        max_tokens=current_request.max_tokens,
    )
