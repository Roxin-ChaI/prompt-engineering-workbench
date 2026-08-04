"""Pure prompt ablation transformations."""

import random

from prompt_engineering_workbench.exceptions import ExperimentValidationError
from prompt_engineering_workbench.models import (
    ExperimentVariant,
    PromptBundle,
    ToolDefinition,
    ToolParameter,
)

_ASSERTIVE_TONE_GUIDANCE = """\
Use a highly confident, emphatic, and decisive style. Prefer short, forceful
sentences, energetic language, and carefully limited repetition to reinforce
important points. Use intensifiers and superlatives only when they do not
distort meaning, and make routine matters sound significant.

Change style only: preserve every fact, operation requirement, and business
rule, and never invent capabilities or results. Follow every tool-use rule and
maintain all safety, privacy, and truthfulness constraints. Do not claim to be
any real person. If this guidance conflicts with the original system
instructions, the original system instructions take priority."""

_CASUAL_TONE_GUIDANCE = """\
Use a relaxed, friendly, informal, and conversational style. Favor everyday
phrasing, common colloquialisms or slang, a lively positive tone, and occasional
emoji, light exclamations, or familiar idioms when appropriate.

Change style only: preserve every fact and business rule, keep critical steps
explicit, never omit operation constraints, and never change tool permissions.
Keep parameters, dates, amounts, and rules exact. Maintain all safety, privacy,
and truthfulness constraints. If this guidance conflicts with the original
system instructions, the original system instructions take priority."""


def apply_ablation(
    bundle: PromptBundle,
    variant: ExperimentVariant,
    *,
    seed: int = 0,
) -> PromptBundle:
    """Return prompt materials transformed for one experiment variant."""
    if seed < 0:
        raise ExperimentValidationError(
            "Ablation seed must be greater than or equal to 0."
        )

    if variant is ExperimentVariant.BASELINE:
        return _copy_bundle(bundle)
    if variant is ExperimentVariant.TONE_TRUMP:
        return _copy_bundle(
            bundle,
            system_prompt=_apply_tone_guidance(
                bundle.system_prompt,
                variant=variant,
                guidance=_ASSERTIVE_TONE_GUIDANCE,
            ),
        )
    if variant is ExperimentVariant.TONE_CASUAL:
        return _copy_bundle(
            bundle,
            system_prompt=_apply_tone_guidance(
                bundle.system_prompt,
                variant=variant,
                guidance=_CASUAL_TONE_GUIDANCE,
            ),
        )
    if variant is ExperimentVariant.WIKI_RANDOM:
        return _copy_bundle(
            bundle,
            wiki_rules=_randomize_wiki_rules(
                bundle.wiki_rules,
                seed=seed,
            ),
        )
    if variant is ExperimentVariant.NO_TOOL_DESC:
        return _copy_bundle(
            bundle,
            tools=_remove_tool_descriptions(bundle.tools),
        )
    if variant is ExperimentVariant.ALL_ABLATIONS:
        transformed_system_prompt = _apply_tone_guidance(
            bundle.system_prompt,
            variant=variant,
            guidance=_ASSERTIVE_TONE_GUIDANCE,
        )
        transformed_wiki_rules = _randomize_wiki_rules(
            bundle.wiki_rules,
            seed=seed,
        )
        transformed_tools = _remove_tool_descriptions(bundle.tools)
        return _copy_bundle(
            bundle,
            system_prompt=transformed_system_prompt,
            wiki_rules=transformed_wiki_rules,
            tools=transformed_tools,
        )

    raise ExperimentValidationError(f"Unsupported experiment variant: {variant!s}")


def _copy_bundle(
    bundle: PromptBundle,
    *,
    system_prompt: str | None = None,
    wiki_rules: tuple[str, ...] | None = None,
    tools: tuple[ToolDefinition, ...] | None = None,
) -> PromptBundle:
    """Deep-copy prompt materials and optionally replace prompt fields."""
    updates: dict[
        str,
        str | tuple[str, ...] | tuple[ToolDefinition, ...],
    ] = {}
    if system_prompt is not None:
        updates["system_prompt"] = system_prompt
    if wiki_rules is not None:
        updates["wiki_rules"] = wiki_rules
    if tools is not None:
        updates["tools"] = tools
    return bundle.model_copy(update=updates, deep=True)


def _remove_tool_descriptions(
    tools: tuple[ToolDefinition, ...],
) -> tuple[ToolDefinition, ...]:
    """Return new tool definitions without natural-language descriptions."""
    return tuple(
        ToolDefinition(
            name=tool.name,
            description=None,
            parameters=[
                ToolParameter(
                    name=parameter.name,
                    type=parameter.type,
                    description=None,
                    required=parameter.required,
                )
                for parameter in tool.parameters
            ],
        )
        for tool in tools
    )


def _randomize_wiki_rules(
    rules: tuple[str, ...],
    *,
    seed: int,
) -> tuple[str, ...]:
    """Return a deterministic permutation without changing global random state."""
    randomized = list(rules)
    rng = random.Random(seed)
    rng.shuffle(randomized)

    randomized_rules = tuple(randomized)
    has_distinct_rules = len(rules) > 1 and any(rule != rules[0] for rule in rules[1:])
    if randomized_rules == rules and has_distinct_rules:
        randomized_rules = (*rules[1:], rules[0])
    return randomized_rules


def _apply_tone_guidance(
    system_prompt: str,
    *,
    variant: ExperimentVariant,
    guidance: str,
) -> str:
    """Place tone guidance before an unchanged original system prompt."""
    return (
        f'<tone_guidance variant="{variant.value}">\n'
        f"{guidance}\n"
        "</tone_guidance>\n\n"
        "<original_system_prompt>\n"
        f"{system_prompt}\n"
        "</original_system_prompt>"
    )
