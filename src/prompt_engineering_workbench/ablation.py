"""Pure prompt ablation transformations."""

from prompt_engineering_workbench.exceptions import ExperimentValidationError
from prompt_engineering_workbench.models import ExperimentVariant, PromptBundle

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

    raise ExperimentValidationError(
        f"Ablation variant '{variant.value}' is not implemented."
    )


def _copy_bundle(
    bundle: PromptBundle,
    *,
    system_prompt: str | None = None,
) -> PromptBundle:
    """Deep-copy prompt materials and optionally replace the system prompt."""
    updates: dict[str, str] = {}
    if system_prompt is not None:
        updates["system_prompt"] = system_prompt
    return bundle.model_copy(update=updates, deep=True)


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
