# Prompt Engineering Workbench v0.2.0

## Added

- Added stable public experiment contracts and categorized errors.
- Added the public in-memory `PromptExperimentRunner`.
- Added a deterministic local task environment and explicit tool handlers.
- Added deterministic single-turn task-instruction user simulation.
- Added task success criteria and deterministic production evaluation.
- Added idempotent owned-resource lifecycle handling.
- Added `PromptExperimentRunnerConfig` and the production DeepSeek factory.

## Compatibility

- Existing `report` CLI behavior is unchanged.
- Existing JSON persistence and Markdown export are unchanged.
- Existing behavior for all six ablation variants is unchanged.
- Direct dependency injection keeps external model-client ownership by default.

## Validation

- 867 offline tests pass.
- Ruff lint, Ruff format checking, and `pip check` pass.
- Real Public Runner E2E passed with `deepseek-v4-flash`, one expected model
  call, one valid `ExperimentResult`, one deterministic evaluation,
  `reward=1.0`, `completed=True`, satisfied criteria, no file side effects, and
  successful close.

## Known limitations

- Production user simulation is deterministic and single-turn.
- Production evaluation checks explicit constraints only; it is not a semantic
  judge, factuality judge, or LLM-as-a-Judge and gives no partial credit.
- DeepSeek is the only production provider adapter.
- Prompt Vault, history, variables, and a template system are not included.
