# 独立实现路线图（历史规划快照）

> **历史规划快照**
>
> 本文记录项目开发早期使用的实施计划，保留原有未来时态、候选目录和阶段
> 设计作为历史依据，不应将其视为当前功能状态。当前版本为 `0.1.0`，实际包
> 结构以 `src/prompt_engineering_workbench` 为准，当前公开 CLI 仅包含
> `report`。离线 CI、发布就绪验证和受控 DeepSeek E2E 已经完成。当前能力、
> 命令、配置、测试和发布状态以 [README.md](../README.md)、源码和
> `.github/workflows/ci.yml` 为准。

以下正文按历史原貌记录规划过程，其中 `prompt_workbench` 候选包名、
`run`/`compare`/`inspect` 候选 CLI 以及未完成阶段描述均不是当前接口承诺。

## 1. 项目边界

`prompt-engineering-workbench` 是一个面向学习与实验的独立 Python 3.12 项目。它借鉴上游“在相同任务上对提示上下文做受控消融”的实验方法，但不复制上游源代码、测试、Shell 脚本、README 文案、目录结构或模块命名。

首个版本 `v0.1.0` 的目标是：

- 在 macOS Terminal 或兼容 shell 中完成安装、测试和运行；
- 使用 DeepSeek OpenAI-compatible API 作为唯一真实模型适配器；
- 支持 baseline、提示模板、语气/组织/工具描述等可组合变体；
- 在可控任务环境中运行多轮模型与工具交互；
- 保存可审计的结构化结果并生成比较报告；
- 默认测试完全离线，不访问 DeepSeek 或其他外部服务；
- 形成连续、真实、可回顾的软件工程提交历史。

不属于 `v0.1.0` 的范围：Web UI、分布式执行、数据库服务、多模型供应商路由、生产级队列、真实用户数据以及自动发布到公共 PyPI。

## 2. 环境前置条件

目标工具链：

- macOS；
- Python 3.12；
- Git；
- zsh 或兼容 shell；
- 项目内虚拟环境 `.venv`。

标准命令统一采用：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

开始实现前必须确认本机可识别 `python3.12`。不能用其他 Python 版本悄悄生成虚拟环境。

## 3. 独立架构

计划采用 `src` 布局，包名使用 `prompt_workbench`，与上游目录和模块命名保持独立：

```text
prompt-engineering-workbench/
  docs/
  examples/
  src/
    prompt_workbench/
      application/
      domain/
      gateways/
      prompting/
      reporting/
      storage/
      console.py
      settings.py
      errors.py
  tests/
    fixtures/
    unit/
    integration/
  .github/
    workflows/
  pyproject.toml
  README.md
  CHANGELOG.md
```

各层职责如下：

| 层 | 职责 | 禁止事项 |
| --- | --- | --- |
| `domain` | 任务、变体、消息、动作、步骤、结果等稳定模型 | 导入 SDK、读取环境变量、写文件 |
| `prompting` | 模板渲染与可组合提示变换 | 调用模型、执行工具 |
| `gateways` | 模型客户端协议、DeepSeek 适配器、Fake client | 包含实验决策 |
| `application` | 任务加载、环境构造、执行循环、评估和实验编排 | 直接调用 OpenAI SDK |
| `storage` | 版本化 JSON 结果、原子写入和读取 | 保存密钥或未脱敏请求头 |
| `reporting` | 聚合、比较和 Markdown/JSON 报告 | 修改原始运行证据 |
| `console` | `run`、`compare`、`inspect` 命令 | 承担领域逻辑 |

核心依赖方向为：外部适配器依赖内部协议，应用服务依赖抽象接口，领域模型不依赖基础设施。

## 4. 核心接口规划

### 4.1 模型客户端

模型端口接收标准化消息、工具定义和生成选项，返回标准化回复、工具调用及 usage。DeepSeek 适配器是唯一允许导入 OpenAI-compatible SDK 的生产模块。

配置固定为：

| 环境变量 | 默认值或要求 |
| --- | --- |
| `DEEPSEEK_API_KEY` | 必填，不提供默认值 |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` |
| `DEEPSEEK_TIMEOUT_SECONDS` | `60` |
| API base URL | 代码常量 `https://api.deepseek.com` |

安全要求：配置对象的 `repr`、日志、结果文件和异常消息不得暴露 Key；`.env` 不提交；测试只能注入占位值并且不能发起网络请求。

### 4.2 提示变体

每个变体实现统一协议：输入不可变的提示上下文，输出新上下文和变换元数据。首版包含：

- identity baseline；
- 模板变量渲染；
- 语气指令变体；
- 规则段落重排变体；
- 工具 description 移除变体；
- 按声明顺序执行的组合变体。

所有变体记录名称、参数、顺序、输入哈希和输出哈希。随机变体必须显式接受 seed。

### 4.3 实验运行

运行配置冻结以下条件：任务集合、变体集合、模型设置、seed、temperature、最大步数、试验次数和输出位置。运行器逐任务创建隔离环境，执行“观察—模型决策—工具/用户反馈”循环，并分别记录：

- 成功结果；
- 模型传输或协议错误；
- 工具调用错误；
- 环境错误；
- 达到步数上限。

不同错误不得被静默转换为同一种零分结果。

### 4.4 结果与报告

原始结果采用带 `schema_version` 的 JSON，按 run ID 隔离目录并原子写入。聚合器只读取原始结果，输出每个变体的任务数、成功数、成功率、平均步数、工具错误率和相对 baseline 指标。报告必须显示样本量，并在样本不足时给出明确提示。

## 5. 测试策略

### 5.1 测试金字塔

- 单元测试：配置校验、领域模型、提示变体、指标计算、序列化和脱敏；
- 组件测试：Fake client + 内存环境 + 临时结果目录；
- CLI 集成测试：在隔离文件系统中调用命令，仍不访问网络；
- 人工验收：用户显式提供凭据后单独执行 DeepSeek 冒烟，不属于 pytest/CI。

### 5.2 Fake client 能力

Fake client 应能按步骤返回预编排响应，并模拟：普通文本、单个工具调用、无效 JSON 参数、空响应、超时、限流、供应商错误和用量信息。测试可断言收到的标准化请求，但 Fake 不得模仿具体 SDK 内部对象。

### 5.3 强制门禁

每个功能提交至少满足相关测试；合并和发布前执行：

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

CI 额外扫描被跟踪文件中的密钥模式，并验证默认测试没有网络依赖。

## 6. 分阶段实施计划

### Phase 1：项目初始化

交付物：Python 包元数据、开发依赖、README、`.gitignore`、最小包骨架和 macOS 使用说明。

验收标准：Python 3.12 虚拟环境可创建；可编辑安装成功；pytest 和 Ruff 可通过 `.venv/bin/python` 运行；`.env` 与结果目录不被跟踪。

### Phase 2：上游研究

交付物：上游分析、实验协议分析、DeepSeek 迁移分析和本路线图。

验收标准：所有结论可追溯到参考仓库；文档明确独立实现边界；不引入任何上游源码或测试。

### Phase 3：基础架构

交付物：类型化配置、异常分类、领域模型、接口协议和相应测试。

验收标准：领域层无外部 SDK 依赖；敏感配置不会出现在字符串表示中；无 API Key 时给出可操作且不泄密的错误。

### Phase 4：DeepSeek 接入

交付物：模型客户端端口、DeepSeek 适配器、可编程 Fake client 和离线测试。

验收标准：业务代码不导入 SDK；base URL 固定；超时可配置；测试拦截全部网络；Key 不进入日志和快照。

### Phase 5：Prompt Engineering 核心

交付物：baseline、模板渲染、提示变体、组合管线、实验配置和 evaluator。

验收标准：变体不修改原对象；seed 可复现；嵌套工具 schema 正确处理；单变量和组合配置都可序列化。

### Phase 6：实验系统

交付物：任务加载器、隔离环境、执行循环、结果存储、恢复语义和报告生成。

验收标准：Fake 驱动完整实验；错误类别不混淆；结果原子写入；报告可从原始数据重建；恢复不会覆盖既有证据。

### Phase 7：CLI

交付物：`run`、`compare`、`inspect` 三个子命令及 macOS 示例。

验收标准：帮助信息清晰；非法参数返回非零状态；路径使用 `pathlib`；CLI 集成测试完全离线。

### Phase 8：工程完善与 v0.1.0

交付物：覆盖率补强、用户文档、贡献指南、GitHub Actions、变更日志和发布检查表。

验收标准：pytest 与 Ruff 全绿；CI 使用 Python 3.12/macOS runner；密钥扫描通过；手工确认后创建 `v0.1.0` 标签和 GitHub Release。

## 7. 建议 Commit 序列

下面 48 个候选提交对应真实交付物。实施时只有在目标完成、相关验证通过且变更可独立理解后才提交；不得为了匹配数量创建空提交或无意义修改。

| # | Phase | Commit message | 独立目标 |
| ---: | --- | --- | --- |
| 1 | 1 | `chore: initialize project structure` | 建立独立 `src`、`tests`、`docs` 基础结构 |
| 2 | 1 | `chore: configure python package metadata` | 配置 Python 3.12 包元数据和入口点 |
| 3 | 1 | `chore: add development dependencies` | 配置 pytest、Ruff 等开发依赖 |
| 4 | 1 | `chore: ignore local and generated files` | 忽略 venv、密钥、缓存和实验输出 |
| 5 | 1 | `docs: add project overview` | 写独立项目目标和 macOS 快速开始 |
| 6 | 2 | `docs: analyze upstream architecture` | 记录目标、结构、流程和测试思想 |
| 7 | 2 | `docs: document experiment methodology` | 固化消融轴、对照条件和指标口径 |
| 8 | 2 | `docs: plan deepseek provider migration` | 记录配置、安全与适配器边界 |
| 9 | 2 | `docs: add implementation roadmap` | 记录阶段、验收门禁和提交计划 |
| 10 | 3 | `feat: add typed application settings` | 实现环境变量读取和默认值 |
| 11 | 3 | `feat: add domain exception taxonomy` | 区分配置、模型、环境、存储等错误 |
| 12 | 3 | `feat: define conversation value objects` | 定义消息、工具和动作模型 |
| 13 | 3 | `feat: define experiment value objects` | 定义任务、变体、步骤和结果模型 |
| 14 | 3 | `feat: define application service ports` | 定义模型、环境、存储等协议 |
| 15 | 3 | `test: cover settings validation and redaction` | 验证默认值、非法值和密钥脱敏 |
| 16 | 3 | `test: cover domain model invariants` | 验证类型约束和不可变规则 |
| 17 | 4 | `feat: add model request and response mapping` | 隔离领域对象与 SDK 对象 |
| 18 | 4 | `feat: add deepseek model adapter` | 实现固定 base URL 的生产适配器 |
| 19 | 4 | `feat: add configurable model timeout` | 将 60 秒默认超时映射到适配层 |
| 20 | 4 | `feat: add programmable fake model client` | 为离线测试提供脚本化响应 |
| 21 | 4 | `test: cover deepseek adapter mapping` | mock SDK 并验证请求、响应和工具映射 |
| 22 | 4 | `test: cover model failures and redaction` | 验证超时、错误映射和无密钥泄漏 |
| 23 | 5 | `feat: add prompt context model` | 定义可变换但输入不可变的上下文 |
| 24 | 5 | `feat: add baseline prompt strategy` | 增加 identity 对照策略 |
| 25 | 5 | `feat: add prompt template renderer` | 支持受控变量渲染与缺失变量错误 |
| 26 | 5 | `feat: add tone instruction variant` | 增加独立语气维度 |
| 27 | 5 | `feat: add seeded rule ordering variant` | 增加可复现规则组织维度 |
| 28 | 5 | `feat: add tool documentation variant` | 递归处理嵌套工具说明 |
| 29 | 5 | `feat: compose prompt variants` | 按声明顺序组合变体并记录元数据 |
| 30 | 5 | `feat: add experiment matrix builder` | 生成 baseline、单因素和组合实验臂 |
| 31 | 5 | `feat: add outcome evaluator` | 计算任务级成功与诊断指标 |
| 32 | 5 | `test: cover prompt variant behavior` | 覆盖不可变性、seed 和嵌套 schema |
| 33 | 5 | `test: cover experiment matrix generation` | 防止条件遗漏或重复 |
| 34 | 6 | `feat: add validated task loader` | 从版本化 fixture 加载任务 |
| 35 | 6 | `feat: add isolated tool environment` | 建立可重置环境和工具执行契约 |
| 36 | 6 | `feat: add bounded execution loop` | 实现多轮交互和步数上限 |
| 37 | 6 | `feat: capture experiment telemetry` | 记录步骤、usage、错误和哈希 |
| 38 | 6 | `feat: add versioned json result store` | 原子写入原始结果并校验 schema |
| 39 | 6 | `feat: add safe experiment resume` | 只复用完整有效的历史单元 |
| 40 | 6 | `feat: aggregate experiment outcomes` | 按实验臂计算统计值 |
| 41 | 6 | `feat: generate comparison reports` | 输出 JSON 与 Markdown 比较报告 |
| 42 | 6 | `test: cover end-to-end offline experiment` | Fake 驱动任务到报告完整流程 |
| 43 | 6 | `test: cover storage recovery and corruption` | 验证原子性、恢复和损坏输入 |
| 44 | 7 | `feat: add experiment run command` | 暴露运行与 dry-run 参数 |
| 45 | 7 | `feat: add result compare command` | 比较一个或多个运行结果 |
| 46 | 7 | `feat: add run inspection command` | 检查配置、任务证据和失败原因 |
| 47 | 7 | `test: cover console workflows` | 离线测试帮助、退出码和文件输出 |
| 48 | 8 | `ci: add macos quality workflow` | 在 macOS/Python 3.12 执行 pytest 与 Ruff |

发布前还应根据实际剩余工作继续产生以下独立提交，而不是提前创建：文档示例、覆盖率补强、密钥扫描、贡献指南、变更日志、发布检查表。这样总历史可以自然达到 50 个左右有意义提交。

## 8. Git 工作方式

每个提交遵循以下步骤：

1. 用 `git status --short` 确认范围；
2. 只暂存本目标相关文件；
3. 运行与改动风险相称的离线测试和 Ruff；
4. 检查差异中没有密钥、`.env`、生成结果或上游复制内容；
5. 使用清晰的 Conventional Commit message 提交；
6. 不执行 reset、clean、squash 或历史重写。

同一功能的实现和测试可以在风险较低时分别提交，但每个中间提交都必须保持可理解、可验证。修复因前一个提交引入的真实问题应作为明确修复提交，不通过“整理历史”隐藏过程。

## 9. CI 与发布路线

GitHub Actions 首先在 `macos-latest`、Python 3.12 上执行安装、pytest、Ruff check 和 Ruff format check。完成工程门禁后按以下顺序发布：

1. 更新 `CHANGELOG.md` 与发布检查表；
2. 本机重新运行完整测试和 Ruff；
3. 推送分支并等待 GitHub Actions 全绿；
4. 检查仓库和历史中无密钥；
5. 创建 annotated tag `v0.1.0`；
6. 推送 tag；
7. 基于变更日志创建 GitHub Release。

标签和 Release 只能在用户明确进入发布阶段后执行。本阶段不创建远程仓库、不调用 DeepSeek、不打标签、不发布。

## 10. 风险与应对

| 风险 | 应对措施 |
| --- | --- |
| DeepSeek 指定模型或工具调用能力与预期不一致 | 适配器保持模型名可配置；在正式实验前进行显式人工冒烟并记录能力门禁 |
| 提示变体同时改变多个变量 | 每个策略单一职责，保存变换清单与前后哈希 |
| 并发导致环境状态串扰 | 每个任务使用独立环境实例；首版先保证串行正确性 |
| API 错误被误计为任务失败 | 结果模型分别记录 transport、protocol、environment 和 task outcome |
| 小样本产生误导结论 | 报告显示样本量、重复次数和置信提示，不内置“预期赢家” |
| 结果覆盖或恢复污染证据 | run ID 隔离、原子写入、来源哈希和只追加恢复策略 |
| Key 出现在日志或异常 | 字段白名单、配置脱敏、异常净化和 CI 密钥扫描 |
| macOS 路径与编码问题 | 使用 `pathlib`、UTF-8 和兼容 shell 集成测试 |
| 提交数量目标诱发碎片化 | 以独立交付物和验证门禁为提交边界，不以数字作为完成标准 |

## 11. 当前阶段完成定义

本次只完成：

- 检查项目目录与 Git 状态；
- 初始化本地 Git 仓库；
- 只读分析上游目标项目；
- 创建 `docs/upstream-analysis.md`；
- 创建 `docs/implementation-roadmap.md`。

明确未执行：Python 环境创建、依赖安装、核心代码、DeepSeek 请求、测试套件实现、远程 GitHub 操作、标签和 Release。
