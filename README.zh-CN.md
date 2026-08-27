[English](README.md) | 简体中文

# Prompt Engineering Workbench

## 项目状态

当前版本：**0.2.0**

Prompt Engineering Workbench 为小型、可审计、可复现的 Prompt Engineering
消融实验提供稳定的公开 Python Runner。

## 项目概述

这是一个使用 DeepSeek OpenAI-compatible Chat Completions API 的 Python
实验工作台。项目将模型适配器、Agent 控制、本地工具执行、任务环境、评估、
持久化、分析和报告拆分为清晰边界，重点是可测试边界与可复现实验证据，而不是
通用多 Agent 平台或生产 SaaS。

## 核心能力

- 六种确定性或可复现随机的 Prompt 消融变体；
- 供应商无关的 `ModelClient` 边界和 DeepSeek 适配器；
- 通过同步本地 `ToolExecutor` 完成结构化 Tool Calling；
- 单步 Agent 和有界多步 Agent；
- 可注入的任务环境、用户模拟和任务评估协议；
- 公开的纯内存 Runner 和显式 DeepSeek production factory；
- 确定性任务成功条件和二元 production evaluation；
- 单任务编排以及同步、顺序批量执行；
- 确定性 JSON 结果和轨迹持久化；
- 结果读取、汇总分析和 Markdown 报告；
- 公开的 `report` CLI；
- 需要显式确认的受控真实 DeepSeek E2E；
- 完全离线的测试和 GitHub Actions CI，包括隔离 Wheel 安装验证。

## 架构与公开边界

项目使用类型化契约和依赖注入。供应商 SDK 只存在于
`deepseek_client.py`；Agent 和实验代码依赖项目协议，而不是 SDK 对象。

当前支持的公开命令行范围有意保持精简：

- `prompt-engineering-workbench report` 读取已有结果 JSON，并生成 Markdown
  批量报告；
- `python -m prompt_engineering_workbench.deepseek_e2e` 是独立门禁的真实验证
  命令。

包根目录已公开受支持的实验契约、Runner、production composition、供应商无关
协议和分类异常。调用方无需导入私有实现模块。

## 环境要求

- Python 3.12 或更高版本；
- 文档中的本地流程使用 macOS Terminal 或兼容 shell；
- 只有明确执行真实请求时才需要 DeepSeek API Key。

## 安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

项目目前没有 PyPI 发布流程。以上命令以 editable 模式安装本地工作区。

## 配置

[`.env.example`](.env.example) 记录了支持的环境变量：

- `DEEPSEEK_API_KEY`：真实供应商访问所必需；
- `DEEPSEEK_MODEL`：默认值为 `deepseek-v4-flash`；
- `DEEPSEEK_TIMEOUT_SECONDS`：默认值为 `60`。

`load_settings()` 只读取进程环境，不会自动加载项目根目录的 `.env`。安全的
本地 shell 流程如下：

```bash
cp .env.example .env
chmod 600 .env

set -a
source .env
set +a
```

变量只对当前 shell 及其子进程有效。Git 已忽略 `.env`，但仍不得强制暂存。
不要把 API Key 写入源码、测试、文档、日志或任何提交文件。

## Prompt 消融变体

| Variant | 已实现行为 |
|---|---|
| `baseline` | 返回深拷贝，不改变提示内容。 |
| `tone_trump` | 在保留原始 system prompt 和约束的同时，前置坚定、强调式语气指导。 |
| `tone_casual` | 在保留事实和约束的同时，前置轻松、对话式语气指导。 |
| `wiki_random` | 使用给定的非负 seed 对 wiki rules 进行确定性重排。 |
| `no_tool_desc` | 删除工具及其参数的自然语言 description，同时保留 schema。 |
| `all_ablations` | 同时应用坚定语气、seed 规则重排和工具 description 移除。 |

所有变换都会返回新的 `PromptBundle`，不会修改输入对象。

## 公开 Python API

稳定公开契约包括 `ExperimentConfig`、`ExperimentResult`、`TaskEvaluation`、
`TaskSuccessCriteria`、供应商无关的 `ModelClient`，以及配置、模型、执行、评估、
工具和生命周期分类异常。`PromptExperimentRunner` 是纯内存执行边界。

Production composition 保持显式：

- `PromptExperimentRunnerConfig` 验证 DeepSeek API Key、模型和 timeout，不读取
  隐藏环境状态；
- `create_prompt_experiment_runner()` 装配 `DeepSeekModelClient`、
  `LocalTaskEnvironmentProvider`、`TaskInstructionUserSimulator` 和
  `DeterministicTaskEvaluator`；
- 任务需要工具时，由调用方显式提供工具定义和本地 handler；
- `runner.run()` 返回 `ExperimentResult`，不会写出报告文件。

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

`TaskSuccessCriteria` 支持要求最终回复、精确回复、必须或禁止出现的回复子串，以及
必须或禁止调用的工具名。`DeterministicTaskEvaluator` 只做字面约束检查：全部满足
时为 `reward=1.0`、`completed=True`；任一不满足时为 `reward=0.0`、
`completed=False`。它不提供 partial credit、语义质量判断、事实性判断或
LLM-as-a-Judge；缺少 success criteria 时会 fail closed。

`TaskInstructionUserSimulator` 是确定性单轮模拟器：使用 Task instruction 作为
user message，在 assistant 最终回复后结束，不增加模型调用。
`LocalTaskEnvironmentProvider` 从显式 tools/handlers 创建隔离 session，使用
`LocalToolExecutor`，不引入隐藏网络访问。

Factory 创建的 Runner 拥有其 `DeepSeekModelClient`。Runner close 幂等、owned
client 只关闭一次，close 后拒绝继续运行；直接依赖注入默认保持 external
ownership。

## 结果持久化与分析

`JsonExperimentResultWriter` 在临时目录中序列化确定性的 UTF-8
`result.json` 和 `trajectory.json`，随后把该目录重命名为最终实验路径，并拒绝
覆盖已有产物。

持久化的 `ExperimentResult` 可以重新校验和读取、按输入顺序汇总，并渲染为
确定性的 Markdown 报告。批量执行是同步、顺序且遇错即停的。

## Report CLI

可用帮助命令：

```bash
python -m prompt_engineering_workbench --help
prompt-engineering-workbench --help
prompt-engineering-workbench report --help
python -m prompt_engineering_workbench.deepseek_e2e --help
```

从一个或多个已有结果文件生成报告：

```bash
prompt-engineering-workbench report \
  --experiment-id batch-001 \
  --result results/task-001/result.json \
  --result results/task-002/result.json \
  --output reports/batch-001.md
```

重复使用 `--result` 可以保留所需任务顺序。命令只创建新输出文件，并拒绝覆盖
已有路径。

## 受控 DeepSeek E2E

> **警告：**下面的命令会执行真实网络请求，并可能产生供应商费用。只有在审查
> 代码并有意把凭据加载到当前进程环境后才能运行。

```bash
python -m prompt_engineering_workbench.deepseek_e2e \
  --confirm-live-api
```

该验证要求使用 `deepseek-v4-flash`，启用 thinking mode，调用一个确定性本地
乘法工具，保留并验证工具轮次中的 `reasoning_content`，然后校验最终 token。
它最多执行两次 Chat Completions 请求，不自动重试，也不保存模型正文或
reasoning。默认测试和 CI 均不会运行此命令。

## v0.2.0 Real Public Runner E2E

生产 root API 已由用户使用 `deepseek-v4-flash` 人工验证：预期的一次模型调用
返回一个有效 `ExperimentResult`、一个 variant 和一次确定性 evaluation，结果为
`reward=1.0`、`completed=True` 且 criteria 满足。Runner 未创建文件并成功关闭；
记录的验证摘要不含 API Key、完整 prompt、task 文本、模型回复或原始供应商
payload。

## 离线测试

激活开发环境后执行：

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

867 项测试通过注入式 Fake 和 Stub 隔离供应商边界，不需要 API Key 或网络连接。
v0.2.0 release baseline 的 pytest、Ruff lint、Ruff format check 和 `pip check`
均已通过。

## 持续集成

GitHub Actions 使用 Ubuntu 和 Python 3.12。工作流执行 Ruff lint 和格式检查、
完整离线 pytest、模块与 editable console script 帮助检查，并构建一个 Wheel，
随后在 checkout 外的隔离环境中安装验证。CI 不使用 API Secret、不调用真实模型，
也不发布构建产物。

## 安全边界

- API Key 只从进程环境读取，不会进入 settings 表示或稳定错误消息。
- Git 忽略 `.env`、本地结果、日志、缓存和构建产物。
- DeepSeek base URL 固定在验证后的 settings 中。
- 真实供应商验证必须显式确认、输出脱敏、人工运行，并与 pytest/CI 隔离。
- 不应使用结果写入器保存凭据或未脱敏的供应商 payload。

## 当前限制

- 公开 CLI 只提供报告生成。
- 实验执行需要通过编程接口组合。
- Batch runner 是同步顺序执行（`concurrency=1`）。
- 当前只实现 `DeepSeekModelClient` 适配器。
- `TaskInstructionUserSimulator` 是确定性单轮模拟器，不是通用多轮用户模拟器。
- Production evaluation 只检查显式任务约束，不提供语义 judge 或 partial credit。
- Prompt Vault、history、variables 和 template system 不属于 v0.2.0。
- `.env` 不会自动加载。
- 真实 E2E 必须人工选择执行；CI 完全离线。
- 当前没有 PyPI 发布流程。
- 要求 Python 3.12 或更高版本。

## 版本与 Changelog

包版本为 `0.2.0`。版本能力、验证结果和已知限制见
[CHANGELOG.md](CHANGELOG.md)。

## License

项目采用 Apache License, Version 2.0，详见 [LICENSE](LICENSE)。

## 参考与致谢

实验设计参考
[`bojieli/ai-agent-book`](https://github.com/bojieli/ai-agent-book)，尤其是
[`chapter2/prompt-engineering`](https://github.com/bojieli/ai-agent-book/tree/main/chapter2/prompt-engineering)。
参考范围包括实验概念、消融方法和评估流程。

本项目是独立重实现，未复制上游源码、测试、脚本、README 文案、目录结构或
实验结果；项目架构、类型模型、实现和测试均独立完成。上游项目与本项目分别遵循
各自许可证；本致谢不表示上游对本项目的认可或背书。

## 文档

- [v0.2.0 Release Notes](docs/release-notes-v0.2.0.md)
- [上游项目分析](docs/upstream-analysis.md)
- [历史实现路线图](docs/implementation-roadmap.md)
