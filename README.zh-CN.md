[English](README.md)

# Prompt Engineering Workbench

Prompt Engineering Workbench 是一个面向可复现提示工程消融实验的 Python
3.12 项目。项目将以小型、可审查的工作台形式，研究受控提示变化如何影响
Agent 行为。

## 项目目标

项目的实验设计参考 `bojieli/ai-agent-book` 中的
[`chapter2/prompt-engineering`](https://github.com/bojieli/ai-agent-book/tree/main/chapter2/prompt-engineering)。
本项目采用独立的架构和实现，不复制上游项目源码。

计划研究以下实验：

- baseline（基线）；
- tone modification（语气修改）；
- wiki rule randomization（规则随机重排）；
- tool description removal（移除工具描述）；
- combined ablations（组合消融）。

项目目标是明确记录实验输入、执行条件与结果，使实验可以复现和审查。

## 模型提供方

项目计划通过 DeepSeek OpenAI-compatible API 使用
`deepseek-v4-flash`。计划使用以下配置变量：

- `DEEPSEEK_API_KEY`；
- `DEEPSEEK_MODEL`；
- `DEEPSEEK_TIMEOUT_SECONDS`。

API base 固定为 `https://api.deepseek.com`。

API Key 不得提交到 Git。自动化测试不会访问真实模型。当前尚未实现
DeepSeek 客户端。

## Windows 开发环境

在项目目录中使用 Windows PowerShell：

```powershell
C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

执行基础质量检查：

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

## 当前状态

目前已完成：

- 上游项目分析；
- 实现路线图；
- Python 包基础；
- 开发质量工具配置；
- 包冒烟测试。

尚未实现：

- DeepSeek API 请求；
- 消融策略；
- Agent 循环；
- 任务环境；
- 轨迹记录；
- 结果比较；
- CLI 命令。

## 文档

- [上游项目分析](docs/upstream-analysis.md)
- [实现路线图](docs/implementation-roadmap.md)
