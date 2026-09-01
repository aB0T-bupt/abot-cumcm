# 当前执行任务：问题三 R10 可复现性收尾

## 状态

- 问题三 R9 核心模型修订已通过复核。
- 当前结论：`NEEDS_REVISION`，仅处理可复现运行、诊断输出和报告措辞。
- 不改变候选集定义、需求锚点、28 日份额场景、raking、价格响应或两阶段 MILP 设计。
- 完成前不要进入问题四。

## 任务 1：补齐逐单品份额诊断

由 `p3_item_demand_scenarios.csv` 和 `p3_item_demand_inputs.csv` 程序化生成：

`results/tables/p3_item_share_diagnostics.csv`

至少包含：

- `item_code`
- `item_name`
- `cat_code`
- `cat_name`
- `share_mean`
- `share_std`
- `share_p05`
- `share_p50`
- `share_p95`
- `share_min`
- `share_max`
- `norm_share`
- `mean_anchor_abs_diff`
- `n_unique_share`

要求：61 行、`item_code` 唯一、所有数值有限；各项份额统计须与 56 场景长表重算一致；锚点最大误差不超过 `1e-6`。

### 分位数校验口径（Codex 修正）

不得断言 `share_p05 <= share_mean <= share_p95`。均值是对数值大小敏感的一阶矩，而 P05/P95 是按排序位置定义的经验分位数；对高度右偏的有限样本，少数极大值可以使 `share_mean > share_p95`，这在统计上完全合法。本数据中两个稀疏单品正是这种情况：56 个场景绝大多数份额很小，但有 2 个场景份额很高，其中一个单品在 2023-06-26 的来源日份额约为 0.38，且该来源日被使用两次。

统一采用以下校验，不为个别单品修改数据或定制分位数：

1. `0 <= share_min <= share_p05 <= share_p50 <= share_p95 <= share_max <= 1`；
2. `share_min <= share_mean <= share_max`；
3. `share_std >= 0`；
4. mean/std/P05/P50/P95/min/max 均与 56 场景长表按同一分位数算法重算一致；
5. 单独统计并披露 `share_mean > share_p95` 的单品数量、代码和右尾来源日期，作为稀疏右偏诊断，而不是判定为失败。

理由：上述规则验证了统计量计算正确性、概率边界和分位数单调性，同时保留真实极端场景。禁止截尾、温莎化、删除高份额场景、把 P95 改成 P97.5，或仅为通过验证而改动已经冻结的 R9 场景。

在 `p3_key_findings.md` 中给出该表入口和全局摘要，不需要把 61 行全部展开到正文。

## 任务 2：修正解释口径

同步修改 `p3_key_findings.md` 和 `handoff/EXECUTION_REPORT.md`：

1. 主候选比保守候选多 12 个，定义是最近一周有批发价证据但无销售记录；
2. 其中 9 个在最近 28 个营业日零销量，另 3 个在最近 28 日有销量；
3. 主集与保守集的比较同时改变候选范围及品类内份额的重新归一，因此约 720 元利润差是“候选定义 + 需求分配变化”的联合敏感性，不能解释为单纯增加可选项导致利润下降；
4. 保留主结果 `-934.22` 元和保守结果 `-214.41` 元的事实陈述，但不作超出模型证据的因果断言。

## 任务 3：扩展验证器

在 `src/verify_problem3.py` 增加自动检查：

- `p3_item_share_diagnostics.csv` 为 61 行且主键唯一；
- 诊断表的 mean/std/P05/P50/P95/min/max 与场景长表逐单品重算一致；
- 校验分位数顺序与样本范围；不得要求均值位于 P05–P95 内；
- 对 `share_mean > share_p95` 的合法右偏单品生成明确诊断清单；
- `q_star <= M_qty_upper`；
- `p3_candidate_audit.csv` 的单品集合等于重建主候选集，并核对主/保守标记，而非只检查 61 行；
- 所有新增数值列无 NaN/Inf。

不得通过删除失败的敏感性行来避免 NaN；`elasticity_lambda0` 仍须保留并披露求解状态。

## 任务 4：端到端完整复跑

当前 `results/logs/problem3_run.log` 以 NaN 转整数异常结束。源码虽已修复格式化逻辑，但必须进行一次修复后的完整运行：

```powershell
python -u src/problem3_optimize.py *> results/logs/problem3_run.log
```

要求：

- 进程退出码为 0；
- 日志采用可读的 UTF-8 编码；
- 日志不含 `Traceback`；
- 日志包含最终完成标记、总耗时、主策略状态和 MIP gap；
- 所有问题三表、图与关键结论均由本次运行重新生成；
- 若新运行数值改变，以新运行结果为准，禁止手工恢复旧值。

建议在脚本末尾明确打印 `PROBLEM3_RUN_COMPLETED`，便于验证器或人工确认。

完整复跑后再执行：

```powershell
python src/verify_problem3.py
```

验证器必须全部通过。

## 完成标准

- 完整优化脚本退出码 0，日志可读且无异常；
- 新增逐单品份额诊断表并通过重算校验；
- 主/保守候选解释已按真实计数修正；
- 验证器覆盖新增检查并全部通过；
- `handoff/EXECUTION_REPORT.md` 更新为 R10，记录两条命令的退出码、验证项总数、最终主数值和运行时间。
