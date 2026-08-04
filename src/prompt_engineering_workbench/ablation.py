"""Pure prompt ablation transformations."""

from prompt_engineering_workbench.exceptions import ExperimentValidationError
from prompt_engineering_workbench.models import ExperimentVariant, PromptBundle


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
        return bundle.model_copy(deep=True)

    raise ExperimentValidationError(
        f"Ablation variant '{variant.value}' is not implemented."
    )
