# Changelog

All notable changes to this project are documented in this file.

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
