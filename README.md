English | [简体中文](README.zh-CN.md)

# Prompt Engineering Workbench

## Project status

Current version: **0.2.0**

Prompt Engineering Workbench provides a stable public Python runner for small,
auditable, and reproducible prompt engineering ablation experiments.

## Overview

This Python workbench uses DeepSeek's OpenAI-compatible Chat Completions API and
separates provider access, agent control, local tool execution, task
environments, evaluation, persistence, analysis, and reporting. Its goal is to
make experiment conditions and evidence testable and reviewable; it is not a
general-purpose multi-agent platform or a production SaaS.

## Core capabilities

- six deterministic or seeded prompt ablation variants;
- a provider-neutral `ModelClient` boundary and a DeepSeek adapter;
- structured Tool Calling through a synchronous local `ToolExecutor`;
- single-step and bounded multi-step Agent execution;
- injected environment, user simulation, and task evaluation protocols;
- a public in-memory runner and explicit DeepSeek production factory;
- deterministic task success criteria and binary production evaluation;
- single-task orchestration and synchronous, ordered batch execution;
- deterministic JSON result and trajectory persistence;
- result loading, aggregate analysis, and Markdown report generation;
- a public `report` CLI;
- an explicitly confirmed, controlled live DeepSeek E2E check;
- offline tests and GitHub Actions CI, including isolated Wheel installation.

## Architecture and public boundaries

The package uses typed contracts and dependency injection. Provider SDK usage is
isolated in `deepseek_client.py`; Agent and experiment code depend on project
protocols instead of SDK objects.

The supported public command-line surface is intentionally small:

- `prompt-engineering-workbench report` reads existing result JSON files and
  creates a Markdown batch report;
- `python -m prompt_engineering_workbench.deepseek_e2e` is a separately gated
  live verification command.

The package root exposes the supported public experiment contracts, runner,
production composition, provider-neutral protocols, and categorized errors.
Consumers do not need to import private implementation modules.

## Requirements

- Python 3.12 or later;
- macOS Terminal or a compatible shell for the documented local workflow;
- a DeepSeek API key only when deliberately running a live request.

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The project has no PyPI publishing workflow. The command above installs the
local checkout in editable mode.

## Configuration

[`.env.example`](.env.example) documents the supported variables:

- `DEEPSEEK_API_KEY` — required for live provider access;
- `DEEPSEEK_MODEL` — defaults to `deepseek-v4-flash`;
- `DEEPSEEK_TIMEOUT_SECONDS` — defaults to `60`.

`load_settings()` reads the process environment only. It does **not** load the
project `.env` file automatically. A local shell workflow is:

```bash
cp .env.example .env
chmod 600 .env

set -a
source .env
set +a
```

These values apply only to the current shell and its child processes. `.env` is
ignored by Git, but do not force-add it. Never put API keys in source code,
tests, documentation, logs, or committed files.

## Prompt ablation variants

| Variant | Implemented behavior |
|---|---|
| `baseline` | Returns a deep copy without changing prompt content. |
| `tone_trump` | Prepends assertive, emphatic style guidance while preserving the original system prompt and constraints. |
| `tone_casual` | Prepends relaxed, conversational style guidance while preserving facts and constraints. |
| `wiki_random` | Reorders wiki rules deterministically with the supplied non-negative seed. |
| `no_tool_desc` | Removes natural-language descriptions from tools and their parameters while preserving the schema. |
| `all_ablations` | Applies assertive tone guidance, seeded rule reordering, and tool-description removal together. |

Transformations return new `PromptBundle` values and do not mutate the input.

## Public Python API

The stable public contracts include `ExperimentConfig`, `ExperimentResult`,
`TaskEvaluation`, `TaskSuccessCriteria`, the provider-neutral `ModelClient`, and
categorized configuration, model, execution, evaluation, tool, and lifecycle
errors. `PromptExperimentRunner` is the in-memory execution boundary.

Production composition is explicit:

- `PromptExperimentRunnerConfig` validates the DeepSeek API key, model, and
  timeout without reading hidden environment state;
- `create_prompt_experiment_runner()` assembles `DeepSeekModelClient`,
  `LocalTaskEnvironmentProvider`, `TaskInstructionUserSimulator`, and
  `DeterministicTaskEvaluator`;
- tools and local handlers are supplied explicitly when a task needs them;
- `runner.run()` returns an `ExperimentResult` and does not write report files.

```python
from prompt_engineering_workbench import (
    EnvironmentName,
    ExperimentConfig,
    ExperimentVariant,
    PromptBundle,
    PromptExperimentRunnerConfig,
    TaskDefinition,
    TaskSuccessCriteria,
    create_prompt_experiment_runner,
)

runner = create_prompt_experiment_runner(
    PromptExperimentRunnerConfig(deepseek_api_key=deepseek_api_key)
)
try:
    result = runner.run(
        bundle=PromptBundle(
            system_prompt="Answer concisely.",
            wiki_rules=("Follow the task instruction.",),
            tools=(),
        ),
        task=TaskDefinition(
            task_id="task-1",
            environment=EnvironmentName.AIRLINE,
            instruction="Include the phrase TASK_COMPLETE in the final response.",
            success_criteria=TaskSuccessCriteria(
                required_response_substrings=("TASK_COMPLETE",),
            ),
        ),
        config=ExperimentConfig(
            experiment_id="experiment-1",
            variant=ExperimentVariant.BASELINE,
            environment=EnvironmentName.AIRLINE,
            task_ids=["task-1"],
            max_steps=1,
            concurrency=1,
        ),
    )
finally:
    runner.close()
```

`TaskSuccessCriteria` supports requiring a final response, an exact response,
required or forbidden response substrings, and required or forbidden tool
names. `DeterministicTaskEvaluator` performs literal constraint checking: all
criteria passing yields `reward=1.0` and `completed=True`; any failure yields
`reward=0.0` and `completed=False`. It provides no partial credit, semantic
quality judgment, factuality judgment, or LLM-as-a-Judge behavior, and fails
closed when criteria are absent.

`TaskInstructionUserSimulator` is deterministic and single-turn: it uses the
task instruction as the user message and stops after the assistant's final
response without another model call. `LocalTaskEnvironmentProvider` creates an
isolated session from explicit tools and handlers, uses `LocalToolExecutor`, and
adds no hidden network access.

A factory-created runner owns its `DeepSeekModelClient`. Closing the runner is
idempotent, closes the owned client exactly once, and prevents further runs.
Direct dependency injection retains external ownership by default.

## Result persistence and analysis

`JsonExperimentResultWriter` serializes deterministic UTF-8 `result.json` and
`trajectory.json` files in a temporary directory, then renames that directory
to its final experiment path. It refuses to replace existing artifacts.

Persisted `ExperimentResult` data can be validated and reloaded, summarized in
input order, and rendered as a deterministic Markdown report. Batch execution
is synchronous, ordered, and fail-fast.

## Report CLI

Available help commands:

```bash
python -m prompt_engineering_workbench --help
prompt-engineering-workbench --help
prompt-engineering-workbench report --help
python -m prompt_engineering_workbench.deepseek_e2e --help
```

Generate a report from one or more existing result files:

```bash
prompt-engineering-workbench report \
  --experiment-id batch-001 \
  --result results/task-001/result.json \
  --result results/task-002/result.json \
  --output reports/batch-001.md
```

Repeat `--result` to preserve the desired task order. The command creates a new
output file and refuses to overwrite an existing path.

## Controlled DeepSeek E2E

> **Warning:** the following command performs a real network operation and may
> incur provider charges. Run it only after reviewing the code and intentionally
> loading credentials into the current process environment.

```bash
python -m prompt_engineering_workbench.deepseek_e2e \
  --confirm-live-api
```

The check requires `deepseek-v4-flash`, enables thinking mode, calls one
deterministic local multiplication tool, preserves and verifies
`reasoning_content` across the tool round, and validates the final token. It
performs at most two Chat Completions requests, has no automatic retry, and does
not save model text or reasoning. Default tests and CI never run this command.

## v0.2.0 Real Public Runner E2E

The production root API was manually verified with `deepseek-v4-flash`: one
expected model call produced one validated `ExperimentResult`, one variant and
one deterministic evaluation, `reward=1.0`, `completed=True`, and satisfied task
criteria. The runner created no files and closed successfully. The recorded
summary contains no API key, prompt, task text, model response, or raw provider
payload.

## Offline testing

With the development environment activated:

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

The 867-test suite uses injected fakes and stubs for provider boundaries and
does not require an API key or a network connection. Pytest, Ruff lint, Ruff
format checking, and `pip check` pass for the v0.2.0 release baseline.

## Continuous integration

GitHub Actions runs on Ubuntu with Python 3.12. It checks Ruff linting and
formatting, runs the complete offline pytest suite, verifies module and editable
console-script help, builds one Wheel, and installs it in an isolated
environment outside the checkout. CI does not use an API secret, does not call a
real model, and does not publish build artifacts.

## Security boundaries

- API keys are loaded only from the process environment and are excluded from
  settings representations and stable error messages.
- `.env`, local outputs, logs, caches, and build artifacts are ignored by Git.
- The DeepSeek base URL is fixed in validated settings.
- Real provider validation is explicit, redacted, manual, and outside pytest/CI.
- Result writers must not be used to persist credentials or unredacted provider
  payloads.

## Current limitations

- The public CLI provides report generation only.
- Experiment execution is available through programmatic composition.
- Batch execution is synchronous and sequential (`concurrency=1`).
- DeepSeek is the only implemented provider adapter.
- `TaskInstructionUserSimulator` is deterministic and single-turn, not a
  general-purpose multi-turn user simulator.
- Production evaluation checks explicit task constraints only; it has no
  semantic judge or partial credit.
- Prompt Vault, history, variables, and a template system are outside v0.2.0.
- `.env` is not loaded automatically.
- Live E2E is manual and opt-in; CI is completely offline.
- There is no PyPI publishing workflow.
- Python 3.12 or later is required.

## Versioning and changelog

The package version is `0.2.0`. See [CHANGELOG.md](CHANGELOG.md) for release
capabilities, verification, and known limitations.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

## References and acknowledgements

The experiment design is inspired by
[`bojieli/ai-agent-book`](https://github.com/bojieli/ai-agent-book), especially
[`chapter2/prompt-engineering`](https://github.com/bojieli/ai-agent-book/tree/main/chapter2/prompt-engineering).
The reference scope is the experimental concept, ablation methodology, and
evaluation flow.

This project is an independent reimplementation. It does not copy upstream
source code, tests, scripts, README prose, directory structure, or experiment
results. Its architecture, typed models, implementation, and tests were created
independently. The upstream project and this project remain subject to their
respective licenses; this acknowledgment does not imply upstream endorsement.

## Documentation

- [v0.2.0 release notes](docs/release-notes-v0.2.0.md)
- [Upstream analysis](docs/upstream-analysis.md)
- [Historical implementation roadmap](docs/implementation-roadmap.md)
