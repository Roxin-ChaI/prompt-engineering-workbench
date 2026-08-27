# Changelog

All notable changes to this project are documented in this file.

## [0.2.0] - 2026-08-27

### Added

- Stable root-package experiment contracts, categorized errors, and the
  provider-neutral `ModelClient` boundary.
- The in-memory `PromptExperimentRunner` for one structured experiment result
  without mandatory JSON or Markdown output.
- `LocalTaskEnvironmentProvider` with explicit tools and handlers, isolated
  sessions, and deterministic `LocalToolExecutor` execution.
- Deterministic single-turn `TaskInstructionUserSimulator` behavior.
- `TaskSuccessCriteria` for final-response, exact-response, substring, and tool
  constraints.
- `DeterministicTaskEvaluator` with binary constraint-satisfaction outcomes.
- Idempotent owned-resource lifecycle and fail-closed behavior after close.
- `PromptExperimentRunnerConfig` and `create_prompt_experiment_runner()` for
  explicit DeepSeek production composition.

### Compatibility

- Existing `report` CLI behavior remains unchanged: existing result JSON is
  still loaded, analyzed, and rendered to Markdown.
- Existing JSON persistence and Markdown export formats remain unchanged.
- All six ablation variants retain their existing behavior.
- Direct dependency injection retains external model-client ownership by
  default.

### Validation

- 867 offline tests pass with Ruff lint, Ruff format checking, and `pip check`.
- A user-run Real Public Runner E2E with `deepseek-v4-flash` completed one
  expected model call, returned a valid `ExperimentResult`, satisfied its
  deterministic criteria with `reward=1.0` and `completed=True`, created no
  files, and closed successfully.

### Known limitations

- `TaskInstructionUserSimulator` is deterministic and single-turn.
- Production evaluation checks explicit constraints only, with no semantic
  judge, factuality judge, or partial credit.
- DeepSeek is the only production provider adapter.
- Prompt Vault, history, variables, and a template system are outside this
  release.

## [0.1.0] - 2026-08-05

### Added

- Typed DeepSeek configuration, domain models, and stable exception boundaries.
- A provider-neutral `ModelClient` protocol and DeepSeek OpenAI-compatible adapter.
- Thinking mode with preserved `reasoning_content` across tool-call rounds.
- Six prompt ablation variants: `baseline`, `tone_trump`, `tone_casual`,
  `wiki_random`, `no_tool_desc`, and `all_ablations`.
- Deterministic local Tool Calling, a single-step Agent, and a bounded multi-step
  Agent loop.
- Injected environment, user simulation, and task evaluation protocols.
- Single-task experiment orchestration and synchronous ordered batch execution.
- Deterministic, atomic JSON result and trajectory persistence.
- Result loading, aggregate analysis, Markdown rendering, and the `report` CLI.
- An explicitly confirmed controlled live DeepSeek E2E verification.
- Offline GitHub Actions CI with Ruff, pytest, CLI checks, Wheel construction,
  and isolated Wheel installation outside the checkout.

### Changed

- `ModelRequest.tool_choice` accepts explicit `None`, which tells the DeepSeek
  adapter to omit the SDK `tool_choice` parameter.
- The default remains `ToolChoice.AUTO`, preserving existing automatic tool
  selection behavior for ordinary requests with tools.

### Verification

- The complete offline pytest suite and Ruff lint/format checks pass.
- Module and editable console-script entry points are verified offline.
- CI builds one Wheel and verifies imports, metadata, CLI entry points, and
  installation outside the source checkout.
- A manually confirmed, controlled DeepSeek E2E verified thinking-mode Tool
  Calling and final-response continuity without persisting model text or
  reasoning.

### Known limitations

- The public CLI currently provides result report generation only; experiment
  execution uses programmatic APIs.
- Batch execution is synchronous and sequential.
- Live E2E requires explicit user confirmation and manual execution.
- `load_settings()` reads the process environment and does not automatically
  load `.env`.
- Python 3.12 or later is required.
- There is no PyPI publishing workflow.
- CI does not execute real model requests.
