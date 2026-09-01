# Agent 协作环境配置说明

> 本文面向需要复用本项目协作方式的队友。完整建模约束见 [`REAL_COMPETITION_MODELING_CONSTRAINTS.md`](REAL_COMPETITION_MODELING_CONSTRAINTS.md)。

## 1. 当前协作结构

本项目采用“一个建模总控 + 一个执行 Agent + 人工阶段确认”的方式：

```text
队员
  └─ 在每问完成、重大口径变化和最终提交时确认
       ↓
Codex / Sol
  ├─ 读题与建模规划
  ├─ 冻结数据和数学口径
  ├─ 编写 Claude CLI 任务书
  ├─ 审核代码、结果、日志和论文证据
  └─ 决定返修或冻结
       ↓
Claude Code CLI（执行框架）
  └─ DeepSeek V4 Flash API（实际执行模型）
       ├─ 编码和调试
       ├─ 运行实验与求解器
       ├─ 生成表格、图形和日志
       └─ 按审核意见返修
```

这里的“Claude”主要指 Claude Code CLI 工具，不代表底层使用 Anthropic Claude 模型。当前环境通过 Anthropic 兼容接口将 Claude Code 路由到 `DeepSeek-V4-Flash`。

## 2. 当前已验证环境

| 组件 | 当前版本或配置 | 用途 |
|---|---|---|
| 操作系统 | Windows 10 | 本地比赛工作站 |
| PowerShell | 7.5.4 | 启动项目、运行 Agent 和脚本 |
| Codex Desktop / CLI | CLI `0.151.0-alpha.7.2` | Sol 建模总控与审核 |
| Codex 主模型 | Sol，按任务选择推理强度 | 复杂建模判断和最终复核 |
| Claude Code | 2.1.252 | 执行 Agent 框架 |
| Claude Code 后端 | `DeepSeek-V4-Flash` | 编码、运行和批量返修 |
| Python | 3.13.5 | 数据分析、预测与优化 |
| Git | 2.53.0.windows.2 | 版本控制与远端同步 |

Windows Terminal 不是必需组件。只要 PowerShell 7、Codex 和 Claude Code 能在项目目录正常启动即可。

## 3. 选择该环境的理由

### 3.1 把昂贵推理留给关键决策

Sol 主要处理题意、证据边界、数学结构、实验设计和审核；DS-V4F 承担代码实现和批量执行。这样可以减少使用多个 Codex 高推理 Agent 带来的额度消耗。

DS-V4F 的调用使用 DeepSeek API 额度，Codex只在规划、编排和审核时消耗自身额度。打开窗口或等待外部脚本不会自行消耗大量额度，主要消耗来自实际模型调用。

### 3.2 保留异构模型交叉检查

规划和审核由 Sol 完成，执行由 DS-V4F 完成。两个模型的错误模式不完全相同，比同一模型同时负责设计、实现和自审更容易暴露接口误解、代码偏差和解释问题。

### 3.3 使用文件而不是聊天传递事实

任务、执行和审核通过仓库中的交接文件传递：

- `handoff/CURRENT_TASK.md`：Sol 下发任务；
- `handoff/EXECUTION_REPORT.md`：执行 Agent 报告实际运行；
- `handoff/REVIEW.md`：Sol 给出审核与返修意见；
- `docs/DECISIONS.md`：保存已经冻结的建模决策。

因此队员不需要在两个对话窗口之间反复复制消息，模型上下文压缩后也能从文件恢复事实。

### 3.4 保留人工决策权

Agent 可以自动完成“规划—执行—审核—返修”循环，但重大题意歧义、模型目标变化、额外权限、提交推送和每问最终验收仍由队员确认。

## 4. 队友的最低安装要求

建议安装：

1. Git；
2. Python 3.11 或更高版本；
3. PowerShell 7；
4. Codex Desktop 或 Codex CLI；
5. Claude Code CLI；
6. 项目需要的 Python 依赖和求解器。

安装完成后，在 PowerShell 中检查：

```powershell
pwsh --version
git --version
python --version
codex --version
claude --version
```

具体版本可以不同，但正式比赛前应由一台主工作站冻结并记录实际版本。不同队员环境混用时，至少保证 Python 主版本、核心库和求解器行为兼容。

## 5. 配置 Claude Code 使用 DeepSeek V4 Flash

DeepSeek 提供 Anthropic 兼容接口。当前环境使用以下变量完成路由：

```text
ANTHROPIC_BASE_URL
ANTHROPIC_AUTH_TOKEN
ANTHROPIC_MODEL=DeepSeek-V4-Flash
ANTHROPIC_DEFAULT_SONNET_MODEL=DeepSeek-V4-Flash
```

其中：

- `ANTHROPIC_BASE_URL` 指向 DeepSeek 当前提供的 Anthropic 兼容接口；
- `ANTHROPIC_AUTH_TOKEN` 保存个人 DeepSeek API 密钥；
- 两个模型变量将 Claude Code 的主模型请求指向 DS-V4F。

API 地址、模型标识和认证方式可能随服务商更新，首次配置时应以 DeepSeek 和 Claude Code 的当前说明为准。

### 安全要求

- API 密钥只能保存在本机安全配置、系统环境变量或凭据管理器中；
- 不得把真实密钥写入仓库、Markdown、脚本、日志或截图；
- 不得把 `.env`、用户配置目录或认证文件提交到 Git；
- 每位队员使用自己的密钥和额度，不共享明文密钥；
- 分享项目之前必须搜索疑似密钥和个人信息。

### 配置后验证

```powershell
claude --version
claude auth status
claude -p "仅回复 READY，并说明当前工作目录名称。不要修改文件。"
```

最后一条命令会产生一次 DeepSeek API 调用。只检查版本和登录状态不足以证明模型路由、网络和额度均可用。

## 6. 推荐启动方式

先进入项目目录：

```powershell
Set-Location -LiteralPath "C:\path\to\modeling-project"
```

然后打开 Codex，并在新任务开头声明：

```text
本项目采用 Sol + Claude Code CLI（DeepSeek V4 Flash 后端）协作。

Sol 负责建模规划、任务下发、审核与冻结；请直接调用当前项目目录中的
Claude CLI 完成编码、实验、出表和返修。Claude 的实际工作必须写入
handoff/EXECUTION_REPORT.md。除重大口径选择、额外权限、提交推送和每问
最终验收外，不需要我中途传话。
```

如果希望自动化程度更低，可以补充：“每次调用 Claude CLI 前先征求我的确认”。

## 7. Codex 调用 Claude CLI 的推荐方式

自动执行时优先使用非交互模式：

```powershell
claude -p "读取 handoff/CURRENT_TASK.md，完成其中任务，并将实际执行情况写入 handoff/EXECUTION_REPORT.md。"
```

推荐闭环：

```text
Sol 写任务书
  → Claude Code / DS-V4F 执行
  → Sol 检查代码、结果和日志
  → 若 NEEDS_REVISION，则更新 REVIEW 并再次调用 Claude
  → 若 APPROVED，则冻结该问并通知队员
```

不建议让两个 Agent 同时修改同一文件。需要并行时，应当按互不重叠的文件或只读检查任务拆分。

## 8. 角色边界

### Sol / 建模总控

- 拆解题目并确定模型结构；
- 冻结样本、单位、变量、假设和证据边界；
- 规定预测切分、优化目标、约束和验收标准；
- 审核时间泄漏、数学可行性、统计解释和结果一致性；
- 决定是否返修、重跑或冻结。

### Claude Code + DS-V4F / 执行 Agent

- 实现数据处理、模型、求解器和验证脚本；
- 管理运行入口、随机种子、异常状态和日志；
- 生成结果表、图表和执行报告；
- 处理性能、依赖、数值稳定性和运行失败；
- 对无法实现或存在冲突的任务及时报告，不擅自改变建模口径。

### 队员

- 决定重大题意和业务歧义；
- 审批额外权限、外部费用、提交和推送；
- 在每问完成时确认审核结论；
- 负责团队协调以及最终比赛责任。

## 9. 额度与运行建议

- 日常规划和快速复核可以使用 Sol 较低或中等推理强度；
- 复杂模型设计、统计争议、优化异常和全题总审再使用 Sol high/xhigh；
- 常规编码、批量实验和机械返修交给 DS-V4F；
- 默认不同时启动多个 Sol 子代理，以免加快 Codex额度消耗；
- 长时间脚本运行期间无需让 Sol 重复轮询，应读取日志或等待进程完成；
- DS-V4F 的费用和速率限制由 DeepSeek 账户承担，与 Codex额度分开管理。

## 10. 已知限制

1. Claude Code 显示的命令名称不能证明底层一定是 Anthropic 模型，必须检查实际路由变量和测试调用；
2. DS-V4F 执行速度快，但不能未经审核自行改变候选集、目标函数、因果含义或论文口径；
3. 外部 API 可能遇到余额、限流、网络和模型版本变化，比赛前必须完成预检；
4. Codex 调用外部 CLI 仍会消耗少量 Codex额度用于任务编排、阅读输出和审核；
5. 自动审核不能替代队员对题面、业务常识和最终提交材料的责任；
6. `model_ready` 不等于 `paper_ready`，更不等于完整的 `competition_ready`。

## 11. 队友配置完成清单

- [ ] 可以在项目目录运行 `codex --version`；
- [ ] 可以运行 `claude --version`；
- [ ] Claude Code 已正确路由到 DS-V4F；
- [ ] 一次只读测试调用成功；
- [ ] Python 依赖和求解器导入成功；
- [ ] Git 身份和远端权限配置完成；
- [ ] API 密钥未出现在仓库和终端截图中；
- [ ] 已阅读本文件和 `REAL_COMPETITION_MODELING_CONSTRAINTS.md`；
- [ ] 已理解 `CURRENT_TASK → EXECUTION_REPORT → REVIEW` 交接循环；
- [ ] 已约定哪些操作必须由队员确认。
