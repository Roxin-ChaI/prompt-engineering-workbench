[简体中文](README.zh-CN.md)

# Prompt Engineering Workbench

Prompt Engineering Workbench is a Python 3.12 project for reproducible prompt
engineering ablation experiments. It is being developed as a small, auditable
workbench for studying how controlled prompt changes affect agent behavior.

## Project goals

The project takes experimental inspiration from
[`chapter2/prompt-engineering`](https://github.com/bojieli/ai-agent-book/tree/main/chapter2/prompt-engineering)
in `bojieli/ai-agent-book`. This workbench uses an independent architecture and
implementation and does not copy the upstream source code.

The planned experiments cover:

- baseline;
- tone modification;
- wiki rule randomization;
- tool description removal;
- combined ablations.

The goal is to keep experiment inputs, execution conditions, and results
explicit enough to reproduce and review.

## Model provider

The project plans to use `deepseek-v4-flash` through the DeepSeek
OpenAI-compatible API. The planned configuration variables are:

- `DEEPSEEK_API_KEY`;
- `DEEPSEEK_MODEL`;
- `DEEPSEEK_TIMEOUT_SECONDS`.

The API base is fixed to `https://api.deepseek.com`.

API keys must never be committed to Git. Automated tests will not access a real
model. The DeepSeek client has not been implemented yet.

## Development setup

Use Windows PowerShell from the project directory:

```powershell
C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Run the foundation checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

## Current status

Completed foundation work:

- upstream analysis;
- implementation roadmap;
- Python package foundation;
- development quality tooling;
- package smoke test.

Not implemented yet:

- DeepSeek API requests;
- ablation strategies;
- Agent loop;
- task environments;
- trajectory recording;
- result comparison;
- CLI commands.

## Documentation

- [Upstream analysis](docs/upstream-analysis.md)
- [Implementation roadmap](docs/implementation-roadmap.md)
