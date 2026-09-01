# 2023 CUMCM C 题：蔬菜自动定价与补货决策

本项目完整实现了 2023 年高教社杯全国大学生数学建模竞赛 C 题的建模流程，包括数据审计、销量规律分析、七日需求与成本预测、品类级定价补货优化、单品级联合决策，以及补充数据建议。

当前状态：**问题 1–4 的建模产物已经总审核并冻结；尚未进行论文整合，因此不是完整比赛提交包。**

## 项目特点

- 原始附件只读，清洗数据、结果表、图形和日志分目录保存；
- 时间序列使用滚动原点验证，多步预测按真实部署方式递归生成，避免未来信息泄漏；
- 价格响应只解释为观察性关系，不宣称因果弹性；
- 补货与定价同时考虑需求不确定性、成本、损耗和历史价格边界；
- 问题 3 使用两阶段 MILP，并独立验证候选集、场景、约束和结果；
- 通过 `CURRENT_TASK → EXECUTION_REPORT → REVIEW` 实现 Agent 任务下发、执行、审核和返修闭环。

## 四个问题

1. 分析 6 个蔬菜品类及活跃单品的销量分布、时间规律和相关关系；
2. 预测 2023-07-01 至 2023-07-07 的品类需求与成本，并优化每日补货量和定价；
3. 从近期具有正销售证据的单品中选择 27–33 个，为 2023-07-01 制定单品级补货与定价方案；
4. 提出库存、促销、货架、天气、竞争价格、供应、新鲜度、客流和单品属性等补充数据建议。

## 主要结果

| 部分 | 冻结结论 |
|---|---|
| 问题 1 | 6 个品类中 4 类以 Gamma、2 类以 Lognormal 拟合最佳；周末相对工作日平均销量提升约 40.7%；89 个活跃单品覆盖约 92.81% 的净销量 |
| 问题 2A | 使用 8×7 滚动验证比较 seasonal-naive、ETS 和 HistGradientBoosting；未来区间由滚动验证绝对残差 P80/P95 构造 |
| 问题 2B | 42 个品类—日期决策的期望总利润约 4160.94 元；42/42 个价格均贴历史 q90，属于给定弹性和可行域下的边界解 |
| 问题 3 | 主候选 49 个、最终入选 33 个；最低品类满足率 0.9944，期望利润 −214.32 元，求解状态 optimal，MIP gap 2.25e-4 |
| 问题 4 | 给出九类新增数据建议，并明确销量删失、促销内生性和采购可得性的证据边界 |

问题 3 的负利润不是程序错误，而是“先尽量提高各品类满足率，再在高覆盖约束下最大化利润”、单品份额不确定性和日末无残值假设共同产生的条件性结果。

## 目录结构

```text
23-c/                 原始题面与附件，只读
data/processed/       可复用的日粒度中间数据
src/                  数据审计、分析、预测、优化和验证脚本
results/tables/       结果表与各问关键发现
results/figures/      论文候选图表
results/logs/         正式运行日志
docs/                 项目背景、建模计划、冻结决策与比赛 SOP
handoff/              Agent 当前任务、执行报告和审核结论
```

## 环境

正式运行环境为 Windows 10、Python 3.13.5，核心依赖包括：

- pandas 2.2.3
- numpy 2.1.3
- scipy 1.15.3
- statsmodels 0.14.4
- scikit-learn 1.6.1
- matplotlib 3.10.0

仓库当前未提供锁定依赖文件。复现前应先建立独立 Python 环境，并核对求解器和上述核心库版本。

## 复现入口

在项目根目录依次运行：

```powershell
python src/eda_baseline.py
python src/problem1_analysis.py
python src/problem2_forecast.py
python src/problem2_optimize.py
python -u src/problem3_optimize.py > results/logs/problem3_run.log 2>&1
python src/verify_problem3.py
```

问题 3 的完整主模型和敏感性分析运行时间约 20 分钟以上，求解器在时限下可能存在小幅运行间差异。正式运行必须保留状态、gap 和日志；不得隐藏超时、次优或失败场景。

重新运行脚本会覆盖部分已冻结结果。若只需阅读项目，请直接查看已有产物；若需复现，建议先确认 Git 工作区干净并保存当前提交号。

## 关键文档

- [项目背景](docs/PROJECT_CONTEXT.md)
- [建模总计划](docs/MODELING_PLAN.md)
- [冻结决策](docs/DECISIONS.md)
- [完整执行报告](handoff/EXECUTION_REPORT.md)
- [最终审核结论](handoff/REVIEW.md)
- [真实比赛建模约束与验收 SOP](docs/REAL_COMPETITION_MODELING_CONSTRAINTS.md)
- [Agent 协作环境配置](docs/AGENT_COLLABORATION_ENVIRONMENT.md)

各问的论文证据摘要位于：

- [问题 1 关键发现](results/tables/p1_key_findings.md)
- [问题 2A 关键发现](results/tables/p2a_key_findings.md)
- [问题 2B 关键发现](results/tables/p2b_key_findings.md)
- [问题 3 关键发现](results/tables/p3_key_findings.md)
- [问题 4 关键发现](results/tables/p4_key_findings.md)

## Agent 协作方式

本项目由 Codex/Sol 负责建模设计、口径冻结和审核，Claude Code 负责代码与实验执行。当前推荐配置为 Claude Code 通过 Anthropic 兼容接口使用 DeepSeek V4 Flash 后端。

新项目可在 Codex 任务开头声明：

```text
本项目采用 Sol + Claude Code CLI（DeepSeek V4 Flash 后端）协作。
Sol 负责建模规划、任务下发、审核与冻结；直接调用当前项目目录中的
Claude CLI 完成编码、实验、出表和返修。每问通过审核后再通知队员确认。
```

详细配置和安全要求见 [Agent 协作环境配置](docs/AGENT_COLLABORATION_ENVIRONMENT.md)。

## 重要限制

- 本仓库完成的是建模与审核，不包含最终论文、排版和官方提交检查；
- 销量是受库存和可售状态约束的需求代理，缺少真实库存与售罄数据；
- 价格弹性为观察性近似，可能受促销、商品组合和价格内生性影响；
- 问题 2B 的最优价格大量贴边，不能解释为无约束最优价；
- 问题 3 使用品类弹性近似单品响应，并采用日末无残值等简化假设；
- 原始赛题附件的再次分发应遵守其来源和比赛组织方的相关规定。

## 使用建议

本仓库适合作为数学建模训练、预测—优化联合建模参考、Agent 协作案例和质量审核样板。复用于其他题目时，应复用证据合同、无泄漏验证、结果追溯和审核门禁，而不是直接套用本题的模型参数或业务结论。
