"""Tests for the pure prompt ablation foundation."""

import builtins
import os
import random
import socket
from collections import Counter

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

TONE_VARIANTS = (
    ExperimentVariant.TONE_TRUMP,
    ExperimentVariant.TONE_CASUAL,
)
IMPLEMENTED_VARIANTS = (
    ExperimentVariant.BASELINE,
    *TONE_VARIANTS,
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


@pytest.mark.parametrize("variant", tuple(ExperimentVariant))
def test_all_current_variants_apply_successfully(variant: ExperimentVariant) -> None:
    assert isinstance(apply_ablation(make_bundle(), variant), PromptBundle)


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


def guidance_text(system_prompt: str) -> str:
    """Extract normalized tone guidance from a rendered system prompt."""
    guidance = system_prompt.split(">\n", maxsplit=1)[1].split(
        "\n</tone_guidance>",
        maxsplit=1,
    )[0]
    return " ".join(guidance.lower().split())


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_wraps_original_prompt_with_stable_structure(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, variant)

    assert isinstance(result, PromptBundle)
    assert result is not bundle
    assert result.system_prompt != bundle.system_prompt
    assert result.system_prompt.startswith(
        f'<tone_guidance variant="{variant.value}">\n'
    )
    assert "</tone_guidance>\n\n<original_system_prompt>\n" in result.system_prompt
    assert result.system_prompt.endswith(
        f"{bundle.system_prompt}\n</original_system_prompt>"
    )
    assert result.system_prompt.count(bundle.system_prompt) == 1
    assert result.system_prompt.index("<tone_guidance") < result.system_prompt.index(
        "<original_system_prompt>"
    )


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_preserves_original_prompt_newlines_and_punctuation(
    variant: ExperimentVariant,
) -> None:
    original = "First line stays exact.\nSecond line: keep $42.00!"
    bundle = PromptBundle(
        system_prompt=original,
        wiki_rules=("Keep this separate.",),
        tools=(),
    )

    result = apply_ablation(bundle, variant)

    assert (
        f"<original_system_prompt>\n{original}\n</original_system_prompt>"
        in result.system_prompt
    )
    assert result.system_prompt.count(original) == 1


def test_assertive_guidance_has_required_style_and_safety_boundaries() -> None:
    result = apply_ablation(make_bundle(), ExperimentVariant.TONE_TRUMP)
    guidance = guidance_text(result.system_prompt)

    for phrase in (
        "highly confident",
        "emphatic",
        "decisive",
        "short, forceful sentences",
        "limited repetition",
        "superlatives",
        "preserve every fact",
        "operation requirement",
        "business rule",
        "never invent capabilities or results",
        "tool-use rule",
        "safety",
        "privacy",
        "truthfulness",
        "real person",
        "original system instructions take priority",
    ):
        assert phrase in guidance
    assert "donald" not in guidance
    assert "president" not in guidance


def test_casual_guidance_has_required_style_and_precision_boundaries() -> None:
    result = apply_ablation(make_bundle(), ExperimentVariant.TONE_CASUAL)
    guidance = guidance_text(result.system_prompt)

    for phrase in (
        "relaxed",
        "friendly",
        "informal",
        "conversational",
        "colloquialisms or slang",
        "positive tone",
        "emoji",
        "preserve every fact",
        "business rule",
        "critical steps",
        "operation constraints",
        "tool permissions",
        "parameters, dates, amounts, and rules exact",
        "safety",
        "privacy",
        "truthfulness",
        "original system instructions take priority",
    ):
        assert phrase in guidance


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_preserves_wiki_tools_and_parameter_order(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, variant)

    assert result.wiki_rules == bundle.wiki_rules
    assert result.tools == bundle.tools
    assert [tool.name for tool in result.tools] == ["lookup", "notify"]
    assert [
        (
            parameter.name,
            parameter.type,
            parameter.description,
            parameter.required,
        )
        for parameter in result.tools[0].parameters
    ] == [
        ("account_id", "string", "Account identifier", True),
        ("include_history", "boolean", "Whether to include history", False),
    ]


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_does_not_modify_input_objects(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()
    before = bundle.model_dump()
    tools = bundle.tools
    first_tool = bundle.tools[0]
    parameter_list = first_tool.parameters
    first_parameter = parameter_list[0]

    apply_ablation(bundle, variant)

    assert bundle.model_dump() == before
    assert bundle.tools is tools
    assert bundle.tools[0] is first_tool
    assert bundle.tools[0].parameters is parameter_list
    assert bundle.tools[0].parameters[0] is first_parameter


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_deep_copies_mutable_nested_state(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, variant)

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


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_does_not_embed_wiki_or_tools_in_system_prompt(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()

    system_prompt = apply_ablation(bundle, variant).system_prompt

    assert bundle.wiki_rules[0] not in system_prompt
    assert bundle.tools[0].description not in system_prompt
    assert bundle.tools[0].parameters[0].name not in system_prompt


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variant_seed_does_not_affect_output(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()

    zero_seed = apply_ablation(bundle, variant, seed=0)
    positive_seed = apply_ablation(bundle, variant, seed=999)

    assert zero_seed == positive_seed


def test_tone_outputs_are_distinct_and_do_not_mix_guidance() -> None:
    bundle = make_bundle()

    assertive = apply_ablation(bundle, ExperimentVariant.TONE_TRUMP)
    casual = apply_ablation(bundle, ExperimentVariant.TONE_CASUAL)

    assert assertive.system_prompt != casual.system_prompt
    assert 'variant="tone_casual"' not in assertive.system_prompt
    assert 'variant="tone_trump"' not in casual.system_prompt
    assert "colloquialisms" not in guidance_text(assertive.system_prompt)
    assert "superlatives" not in guidance_text(casual.system_prompt)


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_repeated_tone_calls_are_deterministic_and_independent(
    variant: ExperimentVariant,
) -> None:
    bundle = make_bundle()

    first = apply_ablation(bundle, variant)
    second = apply_ablation(bundle, variant)

    assert first == second
    assert first is not second
    assert first.tools[0] is not second.tools[0]


@pytest.mark.parametrize("variant", tuple(ExperimentVariant))
def test_negative_seed_rejects_every_variant(variant: ExperimentVariant) -> None:
    with pytest.raises(ExperimentValidationError):
        apply_ablation(make_bundle(), variant, seed=-1)


@pytest.mark.parametrize("variant", TONE_VARIANTS)
def test_tone_variants_do_not_use_external_effects(
    variant: ExperimentVariant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_effect)
    monkeypatch.setattr(builtins, "open", fail_effect)
    monkeypatch.setattr(socket, "create_connection", fail_effect)
    monkeypatch.setattr(DeepSeekModelClient, "complete", fail_effect)

    assert isinstance(apply_ablation(make_bundle(), variant), PromptBundle)


@pytest.mark.parametrize("variant", IMPLEMENTED_VARIANTS)
def test_implemented_variants_do_not_modify_global_random_state(
    variant: ExperimentVariant,
) -> None:
    state_before = random.getstate()

    apply_ablation(make_bundle(), variant, seed=99)

    assert random.getstate() == state_before


def make_wiki_bundle(
    rules: tuple[str, ...] = (
        "Rule one.",
        "Rule two.",
        "Rule three.",
        "Rule four.",
        "Rule five.",
    ),
) -> PromptBundle:
    """Build prompt materials with a caller-selected rule sequence."""
    bundle = make_bundle()
    return PromptBundle(
        system_prompt=bundle.system_prompt,
        wiki_rules=rules,
        tools=bundle.tools,
    )


def test_wiki_random_returns_new_bundle_and_changes_only_rule_order() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=0)

    assert isinstance(result, PromptBundle)
    assert result is not bundle
    assert result.system_prompt == bundle.system_prompt
    assert isinstance(result.wiki_rules, tuple)
    assert len(result.wiki_rules) == len(bundle.wiki_rules)
    assert Counter(result.wiki_rules) == Counter(bundle.wiki_rules)
    assert result.wiki_rules != bundle.wiki_rules
    assert result.tools == bundle.tools


def test_wiki_random_preserves_tools_descriptions_and_parameter_order() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=11)

    assert [tool.name for tool in result.tools] == ["lookup", "notify"]
    assert [tool.description for tool in result.tools] == [
        "Find an account",
        "Notify the customer",
    ]
    assert [
        (
            parameter.name,
            parameter.type,
            parameter.description,
            parameter.required,
        )
        for parameter in result.tools[0].parameters
    ] == [
        ("account_id", "string", "Account identifier", True),
        ("include_history", "boolean", "Whether to include history", False),
    ]


def test_wiki_random_does_not_modify_input_objects() -> None:
    bundle = make_wiki_bundle()
    before = bundle.model_dump()
    wiki_rules = bundle.wiki_rules
    tools = bundle.tools
    first_tool = tools[0]
    parameters = first_tool.parameters
    first_parameter = parameters[0]

    apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=17)

    assert bundle.model_dump() == before
    assert bundle.wiki_rules is wiki_rules
    assert bundle.tools is tools
    assert bundle.tools[0] is first_tool
    assert bundle.tools[0].parameters is parameters
    assert bundle.tools[0].parameters[0] is first_parameter


def test_wiki_random_deep_copies_mutable_nested_state() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=23)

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


def test_wiki_random_is_deterministic_for_same_seed() -> None:
    bundle = make_wiki_bundle()

    first = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=31)
    second = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=31)

    assert first == second
    assert first is not second
    assert first.tools[0] is not second.tools[0]


def test_wiki_random_does_not_depend_on_call_order() -> None:
    bundle = make_wiki_bundle()

    expected = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=37)
    apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=41)
    apply_ablation(bundle, ExperimentVariant.TONE_CASUAL)
    actual = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=37)

    assert actual == expected


@pytest.mark.parametrize("seed", [0, 53])
def test_wiki_random_accepts_nonnegative_seed_and_changes_distinct_rules(
    seed: int,
) -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=seed)

    assert result.wiki_rules != bundle.wiki_rules
    assert Counter(result.wiki_rules) == Counter(bundle.wiki_rules)


def test_wiki_random_negative_seed_error_does_not_echo_bundle_content() -> None:
    bundle = PromptBundle(
        system_prompt="SENSITIVE-WIKI-SYSTEM",
        wiki_rules=("SENSITIVE-RULE-A", "SENSITIVE-RULE-B"),
        tools=(
            ToolDefinition(
                name="sensitive_tool",
                description=None,
                parameters=[ToolParameter(name="sensitive_argument", type="string")],
            ),
        ),
    )

    with pytest.raises(ExperimentValidationError) as exc_info:
        apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=-1)

    message = str(exc_info.value)
    assert "SENSITIVE-WIKI-SYSTEM" not in message
    assert "SENSITIVE-RULE-A" not in message
    assert "sensitive_argument" not in message


def test_wiki_random_handles_single_rule() -> None:
    bundle = make_wiki_bundle(("Only rule.",))

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=0)

    assert result is not bundle
    assert result.wiki_rules == ("Only rule.",)


def test_wiki_random_handles_all_identical_rules() -> None:
    bundle = make_wiki_bundle(("Repeat.", "Repeat.", "Repeat."))

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=7)

    assert result.wiki_rules == bundle.wiki_rules
    assert len(result.wiki_rules) == 3


def test_wiki_random_preserves_duplicate_rule_multiset_and_text() -> None:
    rules = ("Rule A", "Rule B", "Rule A", "Rule C")
    bundle = make_wiki_bundle(rules)

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=13)

    assert result.wiki_rules != rules
    assert Counter(result.wiki_rules) == Counter(rules)
    assert result.wiki_rules.count("Rule A") == 2
    assert all(rule in rules for rule in result.wiki_rules)


def test_two_fixed_seeds_can_produce_different_five_rule_orders() -> None:
    bundle = make_wiki_bundle()

    first = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=1)
    second = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=2)

    assert first.wiki_rules != second.wiki_rules
    assert Counter(first.wiki_rules) == Counter(second.wiki_rules)


def test_wiki_random_does_not_add_tone_or_embed_rules_in_system_prompt() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=61)

    assert result.system_prompt == bundle.system_prompt
    assert "<tone_guidance" not in result.system_prompt
    assert all(rule not in result.system_prompt for rule in bundle.wiki_rules)


def test_wiki_random_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_effect)
    monkeypatch.setattr(builtins, "open", fail_effect)
    monkeypatch.setattr(socket, "create_connection", fail_effect)
    monkeypatch.setattr(DeepSeekModelClient, "complete", fail_effect)

    result = apply_ablation(
        make_wiki_bundle(),
        ExperimentVariant.WIKI_RANDOM,
        seed=67,
    )

    assert isinstance(result, PromptBundle)


def test_tone_then_wiki_call_order_does_not_change_independent_results() -> None:
    bundle = make_wiki_bundle()

    tone_first = apply_ablation(bundle, ExperimentVariant.TONE_TRUMP)
    wiki_second = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=71)
    wiki_first = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=71)
    tone_second = apply_ablation(bundle, ExperimentVariant.TONE_TRUMP)

    assert tone_first == tone_second
    assert wiki_first == wiki_second


def test_wiki_then_baseline_does_not_change_baseline_result() -> None:
    bundle = make_wiki_bundle()

    expected = apply_ablation(bundle, ExperimentVariant.BASELINE)
    apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=73)
    actual = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert actual == expected
    assert actual.wiki_rules == bundle.wiki_rules


def test_no_tool_desc_removes_only_tool_and_parameter_descriptions() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert isinstance(result, PromptBundle)
    assert result is not bundle
    assert result.system_prompt == bundle.system_prompt
    assert result.wiki_rules == bundle.wiki_rules
    assert [tool.name for tool in result.tools] == ["lookup", "notify"]
    assert all(tool.description is None for tool in result.tools)
    assert [
        (
            parameter.name,
            parameter.type,
            parameter.required,
            parameter.description,
        )
        for parameter in result.tools[0].parameters
    ] == [
        ("account_id", "string", True, None),
        ("include_history", "boolean", False, None),
    ]
    assert [
        (
            parameter.name,
            parameter.type,
            parameter.required,
            parameter.description,
        )
        for parameter in result.tools[1].parameters
    ] == [("message", "string", True, None)]


def test_no_tool_desc_does_not_modify_input_objects() -> None:
    bundle = make_bundle()
    before = bundle.model_dump()
    tools = bundle.tools
    first_tool = tools[0]
    parameters = first_tool.parameters
    first_parameter = parameters[0]

    apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert bundle.model_dump() == before
    assert bundle.tools is tools
    assert bundle.tools[0] is first_tool
    assert bundle.tools[0].description == "Find an account"
    assert bundle.tools[0].parameters is parameters
    assert bundle.tools[0].parameters[0] is first_parameter
    assert bundle.tools[0].parameters[0].description == "Account identifier"


def test_no_tool_desc_creates_independent_tools_and_parameters() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert result.tools[0] is not bundle.tools[0]
    assert result.tools[0].parameters is not bundle.tools[0].parameters
    assert result.tools[0].parameters[0] is not bundle.tools[0].parameters[0]

    result.tools[0].description = "Copy-only description"
    result.tools[0].parameters[0].description = "Copy-only parameter"

    assert bundle.tools[0].description == "Find an account"
    assert bundle.tools[0].parameters[0].description == "Account identifier"


def test_no_tool_desc_handles_empty_tools() -> None:
    bundle = PromptBundle(
        system_prompt="Keep the system prompt.",
        wiki_rules=("Keep the rule.",),
        tools=(),
    )

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert result is not bundle
    assert result.system_prompt == bundle.system_prompt
    assert result.wiki_rules == bundle.wiki_rules
    assert result.tools == ()


def test_no_tool_desc_handles_existing_none_and_parameterless_tools() -> None:
    bundle = PromptBundle(
        system_prompt="System.",
        wiki_rules=("Rule.",),
        tools=(
            ToolDefinition(
                name="already_plain",
                description=None,
                parameters=[],
            ),
            ToolDefinition(
                name="mixed",
                description="Remove this",
                parameters=[
                    ToolParameter(
                        name="optional",
                        type="string",
                        description=None,
                        required=False,
                    ),
                    ToolParameter(
                        name="required",
                        type="integer",
                        description="Remove this too",
                        required=True,
                    ),
                ],
            ),
        ),
    )

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert result is not bundle
    assert [tool.name for tool in result.tools] == ["already_plain", "mixed"]
    assert result.tools[0] is not bundle.tools[0]
    assert result.tools[0].description is None
    assert result.tools[0].parameters == []
    assert [
        (parameter.name, parameter.type, parameter.required, parameter.description)
        for parameter in result.tools[1].parameters
    ] == [
        ("optional", "string", False, None),
        ("required", "integer", True, None),
    ]
    assert result.tools[1].parameters[0] is not bundle.tools[1].parameters[0]


def test_no_tool_desc_all_none_still_returns_fresh_nested_objects() -> None:
    bundle = PromptBundle(
        system_prompt="System.",
        wiki_rules=("Rule.",),
        tools=(
            ToolDefinition(
                name="plain",
                description=None,
                parameters=[
                    ToolParameter(
                        name="value",
                        type="string",
                        description=None,
                    )
                ],
            ),
        ),
    )

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert result == bundle
    assert result is not bundle
    assert result.tools[0] is not bundle.tools[0]
    assert result.tools[0].parameters[0] is not bundle.tools[0].parameters[0]


@pytest.mark.parametrize("seed", [0, 79])
def test_no_tool_desc_accepts_nonnegative_seed(seed: int) -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC, seed=seed)

    assert all(tool.description is None for tool in result.tools)


def test_no_tool_desc_seed_does_not_affect_output() -> None:
    bundle = make_bundle()

    zero_seed = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC, seed=0)
    positive_seed = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC, seed=83)

    assert zero_seed == positive_seed


def test_no_tool_desc_negative_seed_error_does_not_echo_descriptions() -> None:
    bundle = PromptBundle(
        system_prompt="SENSITIVE-SYSTEM",
        wiki_rules=("SENSITIVE-WIKI",),
        tools=(
            ToolDefinition(
                name="sensitive_tool",
                description="SENSITIVE-TOOL-DESCRIPTION",
                parameters=[
                    ToolParameter(
                        name="sensitive_parameter",
                        type="string",
                        description="SENSITIVE-PARAMETER-DESCRIPTION",
                    )
                ],
            ),
        ),
    )

    with pytest.raises(ExperimentValidationError) as exc_info:
        apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC, seed=-1)

    message = str(exc_info.value)
    assert "SENSITIVE-TOOL-DESCRIPTION" not in message
    assert "SENSITIVE-PARAMETER-DESCRIPTION" not in message
    assert "SENSITIVE-SYSTEM" not in message


def test_no_tool_desc_does_not_add_tool_data_or_tone_to_system_prompt() -> None:
    bundle = make_bundle()

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert result.system_prompt == bundle.system_prompt
    assert "<tone_guidance" not in result.system_prompt
    assert bundle.tools[0].name not in result.system_prompt
    assert bundle.tools[0].description not in result.system_prompt


def test_no_tool_desc_does_not_randomize_wiki() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC, seed=89)

    assert result.wiki_rules == bundle.wiki_rules


def test_no_tool_desc_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_effect)
    monkeypatch.setattr(builtins, "open", fail_effect)
    monkeypatch.setattr(socket, "create_connection", fail_effect)
    monkeypatch.setattr(DeepSeekModelClient, "complete", fail_effect)

    result = apply_ablation(make_bundle(), ExperimentVariant.NO_TOOL_DESC)

    assert isinstance(result, PromptBundle)


def test_no_tool_desc_then_baseline_does_not_change_baseline_result() -> None:
    bundle = make_bundle()

    expected = apply_ablation(bundle, ExperimentVariant.BASELINE)
    apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)
    actual = apply_ablation(bundle, ExperimentVariant.BASELINE)

    assert actual == expected
    assert actual.tools[0].description == "Find an account"


def test_wiki_then_no_tool_desc_calls_remain_independent() -> None:
    bundle = make_wiki_bundle()

    wiki_first = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=97)
    plain_second = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)
    plain_first = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)
    wiki_second = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=97)

    assert wiki_first == wiki_second
    assert plain_first == plain_second
    assert wiki_first.tools[0].description == "Find an account"
    assert plain_first.wiki_rules == bundle.wiki_rules


def test_repeated_no_tool_desc_calls_are_equal_and_independent() -> None:
    bundle = make_bundle()

    first = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)
    second = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert first == second
    assert first is not second
    assert first.tools[0] is not second.tools[0]
    assert first.tools[0].parameters[0] is not second.tools[0].parameters[0]


def test_all_ablations_matches_three_single_factor_transforms() -> None:
    bundle = make_wiki_bundle()

    combined = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=101)
    tone = apply_ablation(bundle, ExperimentVariant.TONE_TRUMP)
    wiki = apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=101)
    tools = apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)

    assert isinstance(combined, PromptBundle)
    assert combined is not bundle
    assert guidance_text(combined.system_prompt) == guidance_text(tone.system_prompt)
    assert combined.wiki_rules == wiki.wiki_rules
    assert combined.tools == tools.tools


def test_all_ablations_uses_assertive_guidance_and_combined_label() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=103)
    guidance = guidance_text(result.system_prompt)

    assert result.system_prompt.startswith('<tone_guidance variant="all_ablations">\n')
    assert 'variant="tone_trump"' not in result.system_prompt
    assert 'variant="tone_casual"' not in result.system_prompt
    assert "highly confident" in guidance
    assert "short, forceful sentences" in guidance
    assert "original system instructions take priority" in guidance
    assert "colloquialisms or slang" not in guidance
    assert "emoji" not in guidance
    assert result.system_prompt.endswith(
        f"<original_system_prompt>\n{bundle.system_prompt}\n</original_system_prompt>"
    )
    assert result.system_prompt.count(bundle.system_prompt) == 1
    assert result.system_prompt.index("<tone_guidance") < result.system_prompt.index(
        "<original_system_prompt>"
    )


def test_all_ablations_keeps_wiki_and_tool_data_out_of_system_prompt() -> None:
    bundle = make_wiki_bundle()

    system_prompt = apply_ablation(
        bundle,
        ExperimentVariant.ALL_ABLATIONS,
        seed=107,
    ).system_prompt

    assert all(rule not in system_prompt for rule in bundle.wiki_rules)
    assert bundle.tools[0].name not in system_prompt
    assert bundle.tools[0].description not in system_prompt
    assert bundle.tools[0].parameters[0].name not in system_prompt


def test_all_ablations_preserves_input_and_deep_copies_nested_state() -> None:
    bundle = make_wiki_bundle()
    before = bundle.model_dump()
    wiki_rules = bundle.wiki_rules
    tools = bundle.tools
    first_tool = tools[0]
    parameters = first_tool.parameters
    first_parameter = parameters[0]

    result = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=109)

    assert bundle.model_dump() == before
    assert bundle.wiki_rules is wiki_rules
    assert bundle.tools is tools
    assert bundle.tools[0] is first_tool
    assert bundle.tools[0].parameters is parameters
    assert bundle.tools[0].parameters[0] is first_parameter
    assert result.tools[0] is not bundle.tools[0]
    assert result.tools[0].parameters is not bundle.tools[0].parameters
    assert result.tools[0].parameters[0] is not bundle.tools[0].parameters[0]


def test_all_ablations_preserves_wiki_multiset_and_tool_schema() -> None:
    bundle = make_wiki_bundle()

    result = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=113)

    assert isinstance(result.wiki_rules, tuple)
    assert result.wiki_rules != bundle.wiki_rules
    assert Counter(result.wiki_rules) == Counter(bundle.wiki_rules)
    assert [tool.name for tool in result.tools] == ["lookup", "notify"]
    assert all(tool.description is None for tool in result.tools)
    assert [
        (parameter.name, parameter.type, parameter.required, parameter.description)
        for parameter in result.tools[0].parameters
    ] == [
        ("account_id", "string", True, None),
        ("include_history", "boolean", False, None),
    ]


def test_all_ablations_seed_changes_only_wiki_randomization() -> None:
    bundle = make_wiki_bundle()

    first = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=1)
    first_repeat = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=1)
    second = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=2)

    assert first == first_repeat
    assert first is not first_repeat
    assert first.wiki_rules != second.wiki_rules
    assert first.system_prompt == second.system_prompt
    assert first.tools == second.tools


@pytest.mark.parametrize("seed", [0, 127])
def test_all_ablations_accepts_nonnegative_seed(seed: int) -> None:
    result = apply_ablation(
        make_wiki_bundle(),
        ExperimentVariant.ALL_ABLATIONS,
        seed=seed,
    )

    assert isinstance(result, PromptBundle)


def test_all_ablations_negative_seed_error_does_not_echo_input() -> None:
    bundle = PromptBundle(
        system_prompt="SENSITIVE-ALL-SYSTEM",
        wiki_rules=("SENSITIVE-ALL-WIKI",),
        tools=(
            ToolDefinition(
                name="sensitive_tool",
                description="SENSITIVE-ALL-DESCRIPTION",
                parameters=[ToolParameter(name="sensitive_argument", type="string")],
            ),
        ),
    )

    with pytest.raises(ExperimentValidationError) as exc_info:
        apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=-1)

    message = str(exc_info.value)
    assert "SENSITIVE-ALL-SYSTEM" not in message
    assert "SENSITIVE-ALL-WIKI" not in message
    assert "SENSITIVE-ALL-DESCRIPTION" not in message
    assert "sensitive_argument" not in message


def test_all_ablations_handles_single_rule() -> None:
    base = make_bundle()
    bundle = PromptBundle(
        system_prompt=base.system_prompt,
        wiki_rules=("Only rule.",),
        tools=base.tools,
    )

    result = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=131)

    assert result.wiki_rules == ("Only rule.",)
    assert all(tool.description is None for tool in result.tools)
    assert all(
        parameter.description is None
        for tool in result.tools
        for parameter in tool.parameters
    )
    assert "highly confident" in guidance_text(result.system_prompt)


def test_all_ablations_handles_empty_tools() -> None:
    bundle = PromptBundle(
        system_prompt="System.",
        wiki_rules=("Rule one.", "Rule two.", "Rule three.", "Rule four."),
        tools=(),
    )

    result = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=133)

    assert result.tools == ()
    assert result.wiki_rules != bundle.wiki_rules
    assert Counter(result.wiki_rules) == Counter(bundle.wiki_rules)
    assert "highly confident" in guidance_text(result.system_prompt)


def test_all_ablations_handles_identical_rules_and_none_descriptions() -> None:
    bundle = PromptBundle(
        system_prompt="System.",
        wiki_rules=("Repeat.", "Repeat.", "Repeat."),
        tools=(
            ToolDefinition(
                name="plain",
                description=None,
                parameters=[
                    ToolParameter(name="value", type="string", description=None)
                ],
            ),
        ),
    )

    result = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=137)

    assert result.wiki_rules == bundle.wiki_rules
    assert result.tools[0].description is None
    assert result.tools[0].parameters[0].description is None
    assert result.tools[0] is not bundle.tools[0]
    assert result.tools[0].parameters[0] is not bundle.tools[0].parameters[0]
    assert "highly confident" in guidance_text(result.system_prompt)


def test_all_ablations_does_not_use_external_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_effect(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"external effect is forbidden: {args}, {kwargs}")

    monkeypatch.setattr(os, "getenv", fail_effect)
    monkeypatch.setattr(builtins, "open", fail_effect)
    monkeypatch.setattr(socket, "create_connection", fail_effect)
    monkeypatch.setattr(DeepSeekModelClient, "complete", fail_effect)

    result = apply_ablation(
        make_wiki_bundle(),
        ExperimentVariant.ALL_ABLATIONS,
        seed=139,
    )

    assert isinstance(result, PromptBundle)


def test_all_ablations_does_not_depend_on_other_variant_call_order() -> None:
    bundle = make_wiki_bundle()

    expected = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=149)
    apply_ablation(bundle, ExperimentVariant.TONE_TRUMP)
    apply_ablation(bundle, ExperimentVariant.WIKI_RANDOM, seed=151)
    apply_ablation(bundle, ExperimentVariant.NO_TOOL_DESC)
    apply_ablation(bundle, ExperimentVariant.BASELINE)
    actual = apply_ablation(bundle, ExperimentVariant.ALL_ABLATIONS, seed=149)

    assert actual == expected
    assert apply_ablation(bundle, ExperimentVariant.BASELINE) == bundle
