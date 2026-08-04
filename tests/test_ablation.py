"""Tests for the pure prompt ablation foundation."""

import builtins
import os
import random
import socket

import pytest

from prompt_engineering_workbench.ablation import apply_ablation
from prompt_engineering_workbench.deepseek_client import DeepSeekModelClient
from prompt_engineering_workbench.exceptions import ExperimentValidationError
from prompt_engineering_workbench.models import (
    ExperimentVariant,
    PromptBundle,
    ToolDefinition,
    ToolParameter,
)

UNIMPLEMENTED_VARIANTS = (
    ExperimentVariant.TONE_TRUMP,
    ExperimentVariant.TONE_CASUAL,
    ExperimentVariant.WIKI_RANDOM,
    ExperimentVariant.NO_TOOL_DESC,
    ExperimentVariant.ALL_ABLATIONS,
)


def make_bundle() -> PromptBundle:
    """Build ordered prompt materials with nested tool parameters."""
    return PromptBundle(
        system_prompt="Follow the policy exactly.",
        wiki_rules=(
            "Verify the account first.",
            "Confirm changes before applying them.",
        ),
        tools=(
            ToolDefinition(
                name="lookup",
                description="Find an account",
                parameters=[
                    ToolParameter(
                        name="account_id",
                        type="string",
                        description="Account identifier",
                        required=True,
                    ),
                    ToolParameter(
                        name="include_history",
                        type="boolean",
                        description="Whether to include history",
                    ),
                ],
            ),
            ToolDefinition(
                name="notify",
                description="Notify the customer",
                parameters=[
                    ToolParameter(
                        name="message",
                        type="string",
                        description="Notification text",
                        required=True,
                    )
                ],
            ),
        ),
    )


def test_baseline_returns_prompt_bundle() -> None:
    result = apply_ablation(make_bundle(), ExperimentVariant.BASELINE)

    assert isinstance(result, PromptBundle)


def test_baseline_returns_new_instance() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert result is not bundle
    assert result == bundle


def test_baseline_preserves_system_prompt_exactly() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert result.system_prompt == bundle.system_prompt


def test_baseline_preserves_wiki_content_and_order() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert result.wiki_rules == (
        "Verify the account first.",
        "Confirm changes before applying them.",
    )


def test_baseline_preserves_tool_content_and_order() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert result.tools == bundle.tools
    assert [tool.name for tool in result.tools] == ["lookup", "notify"]


def test_baseline_preserves_tool_parameter_content_and_order() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.BASELINE)

    parameters = result.tools[0].parameters
    assert [
        (parameter.name, parameter.type, parameter.description, parameter.required)
        for parameter in parameters
    ] == [
        ("account_id", "string", "Account identifier", True),
        ("include_history", "boolean", "Whether to include history", False),
    ]


def test_baseline_does_not_modify_input_bundle_or_nested_objects() -> None:
    bundle = make_bundle()
    before = bundle.model_dump()
    tools = bundle.tools
    parameter_list = bundle.tools[0].parameters
    parameters = tuple(parameter_list)

    apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert bundle.model_dump() == before
    assert bundle.tools is tools
    assert bundle.tools[0].parameters is parameter_list
    assert tuple(bundle.tools[0].parameters) == parameters


def test_baseline_deep_copies_mutable_nested_tool_state() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert result.tools[0] is not bundle.tools[0]
    assert result.tools[0].parameters is not bundle.tools[0].parameters
    assert result.tools[0].parameters[0] is not bundle.tools[0].parameters[0]

    result.tools[0].description = "Changed copy"
    result.tools[0].parameters[0].description = "Changed parameter copy"
    result.tools[0].parameters.append(ToolParameter(name="copy_only", type="string"))

    assert bundle.tools[0].description == "Find an account"
    assert bundle.tools[0].parameters[0].description == "Account identifier"
    assert [parameter.name for parameter in bundle.tools[0].parameters] == [
        "account_id",
        "include_history",
    ]


def test_baseline_accepts_zero_seed() -> None:
    bundle = make_bundle()

    assert apply_ablation(bundle, ExperimentVariant.BASELINE, seed=0) == bundle


def test_positive_seed_does_not_change_baseline() -> None:
    bundle = make_bundle()

    zero_seed = apply_ablation(bundle, ExperimentVariant.BASELINE, seed=0)
    positive_seed = apply_ablation(bundle, ExperimentVariant.BASELINE, seed=42)

    assert positive_seed == zero_seed


def test_negative_seed_raises_experiment_validation_error() -> None:
    with pytest.raises(ExperimentValidationError):
        apply_ablation(make_bundle(), ExperimentVariant.BASELINE, seed=-1)


def test_negative_seed_error_does_not_echo_bundle_content() -> None:
    bundle = PromptBundle(
        system_prompt="SENSITIVE-PROMPT",
        wiki_rules=("SENSITIVE-WIKI",),
        tools=(
            ToolDefinition(
                name="sensitive_tool",
                description=None,
                parameters=[
                    ToolParameter(
                        name="sensitive_argument",
                        type="string",
                    )
                ],
            ),
        ),
    )

    with pytest.raises(ExperimentValidationError) as exc_info:
        apply_ablation(bundle, ExperimentVariant.BASELINE, seed=-1)

    message = str(exc_info.value)
    assert "SENSITIVE-PROMPT" not in message
    assert "SENSITIVE-WIKI" not in message
    assert "sensitive_argument" not in message


@pytest.mark.parametrize("variant", UNIMPLEMENTED_VARIANTS)
def test_unimplemented_variant_is_rejected(variant: ExperimentVariant) -> None:
    bundle = make_bundle()

    with pytest.raises(ExperimentValidationError) as exc_info:
        apply_ablation(bundle, variant)

    message = str(exc_info.value)
    assert variant.value in message
    assert "not implemented" in message
    assert bundle.system_prompt not in message
    assert bundle.wiki_rules[0] not in message
    assert bundle.tools[0].parameters[0].name not in message


def test_baseline_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_effect)
    monkeypatch.setattr(builtins, "open", fail_effect)
    monkeypatch.setattr(socket, "create_connection", fail_effect)
    monkeypatch.setattr(DeepSeekModelClient, "complete", fail_effect)

    bundle = make_bundle()

    assert apply_ablation(bundle, ExperimentVariant.BASELINE) == bundle


def test_repeated_baseline_calls_are_equal_and_independent() -> None:
    bundle = make_bundle()

    first = apply_ablation(bundle, ExperimentVariant.BASELINE)
    second = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert first == second
    assert first is not second
    assert first.tools[0] is not second.tools[0]


def test_baseline_does_not_depend_on_call_order() -> None:
    bundle = make_bundle()

    expected = apply_ablation(bundle, ExperimentVariant.BASELINE, seed=7)
    apply_ablation(bundle, ExperimentVariant.BASELINE, seed=0)
    actual = apply_ablation(bundle, ExperimentVariant.BASELINE, seed=7)

    assert actual == expected


def test_baseline_does_not_modify_global_random_state() -> None:
    state_before = random.getstate()

    apply_ablation(make_bundle(), ExperimentVariant.BASELINE, seed=99)

    assert random.getstate() == state_before
