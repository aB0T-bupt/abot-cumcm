# Execution Report

## Status

**completed** —— 阶段 0、问题 1、问题 2A、问题 2B（已 APPROVED）与问题 3（单品选择、补货与定价联合决策，R8→R9→R10 修订）均已执行并验证。问题 3 R10 可复现性收尾完成（端到端复跑、逐单品份额诊断表、解释口径修正、验证器 89/89），等待 Codex 审核。

## Revision log

- **R1（阶段 0 基线）**：建立 `src/eda_baseline.py` → REVIEW NEEDS_REVISION。
- **R2（阶段 0 修订）**：修复 M1–M3、m1–m2 → REVIEW **APPROVED**。
- **R3（问题 1）**：建立 `src/problem1_analysis.py` → REVIEW NEEDS_REVISION。
- **R4（问题 1 修订）**：修复 M1/M2/M3、m1–m3 → REVIEW **APPROVED**。
- **R5（问题 2A）**：建立 `src/problem2_forecast.py`，完成需求/成本七日预测、D1/D2 价格响应估计与加成边界 → REVIEW **APPROVED**。
- **R6（问题 2A 返修）**：区间口径改为对称绝对残差 P80/P95 并输出经验覆盖率表；废除 ETS/HistGB 静默回退；修复 lambda 离散横轴与两张预测图日期标签 → REVIEW **APPROVED**。
- **R7（问题 2B）**：建立 `src/problem2_optimize.py`，完成品类日补货—定价联合优化、同口径基线比较与五维敏感性。主策略 42/42 品类日最优 m 贴 q90（边界解，如实报告）。敏感性「相对基线」采用同口径基线（成本/需求/损耗场景基线随场景重算），避免口径混用。
- **R8（问题 3）**：建立 `src/problem3_optimize.py`，完成单品选择、补货与定价联合决策（27–33 个单品、两阶段 MILP、56 场景）。主策略 33 单品、总利润 104.43 元、min 品类满足率 0.995（rho*=1.0000）、30/33 贴边界；15/33 单品期望利润为负（强补满强制入项）；保守候选集利润为主候选 5.6 倍（候选集定义比参数更影响利润）。独立验证 `src/verify_problem3.py` 39/39 通过。→ REVIEW **NEEDS_REVISION**（P0：56 场景品类内单品份额完全不变）。
- **R9（问题 3 修订）**：重建需求场景为「最近 28 营业日品类内单品份额 ×2 + 2B 56 品类残差（seed=42 置换配对）+ IPF/raking」；份额随场景波动（每品类 28 个唯一份额向量）、单品 56 场景平均份额=锚点（≤1e-6）。修正后重新求解：主策略 33 单品、总期望利润 −934.22 元（份额不确定性下 99.5% 覆盖保证强制过度订货）、min 满足率 0.9950、32/33 贴边界；保守集 −214.41 元（优于主集 720 元）。修复 cost/mref 表 item_code 主键、新增 M_i 审计表、敏感性加 tau 维度（13 场景）。独立验证 `src/verify_problem3.py` 63/63 通过。
- **R10（问题 3 可复现性收尾，本轮）**：修复敏感性 NaN 格式化（原 `int(r['n_selected'])` 崩溃）后，`python -u src/problem3_optimize.py > results/logs/problem3_run.log 2>&1` 端到端完整复跑**退出码 0**，日志 UTF-8 可读、无 Traceback、含 `PROBLEM3_RUN_COMPLETED`。新增逐单品份额诊断表 `p3_item_share_diagnostics.csv`（61 行、主键唯一、数值有限；share_mean/std/min/P05/P50/P95/max/norm_share/mean_anchor_abs_diff/n_unique_share，七项统计与 56 场景长表逐单品重算一致；按 Codex 修正口径**不要求**均值位于 P05–P95，对 2 个合法稀疏右偏单品 102900011031216/102900011030929 单独披露高份额来源日期，未截尾/温莎化/删除）。修正主/保守候选解释（12 个额外单品=最近一周有批发价证据但无销售记录，其中 **9 个**近 28 营业日零销量、**3 个**近 28 日有销量；约 720 元差距为「候选定义 + 需求分配变化」的联合敏感性，不作超出证据的因果断言）。报告文本改为从 `summ`/`sens_df` 动态取值，杜绝硬编码旧值。最终主策略 33 单品、**总期望利润 −934.65 元**、min 满足率 0.9950、32/33 贴边界、status=optimal、MIP gap=9.71e-04、运行总耗时 1605.5s。验证器扩展至 **89 项断言**，`python src/verify_problem3.py` **89/89 通过**（退出码 0）。新运行数值与 R9 略有差异（主 −934.65 vs −934.22；本次 elasticity_lambda0、beta_0.75x 两场景 300s 时限内阶段二无可行解，如实记录为失败行 NaN + solver_status 披露），按新运行结果为准，禁止手工恢复旧值。

## Files changed

新增（问题 2A）：
- `src/problem2_forecast.py` —— 问题 2A 全流程脚本（可复现，seed=42）
- `results/tables/p2_demand_cv_metrics.csv`
- `results/tables/p2_demand_forecast.csv`
- `results/tables/p2_cost_cv_metrics.csv`
- `results/tables/p2_cost_forecast.csv`
- `results/tables/p2_unconstrained_elasticity.csv`
- `results/tables/p2_elasticity_pooling_cv.csv`
- `results/tables/p2_constrained_elasticity.csv`
- `results/tables/p2_markup_bounds.csv`
- `results/tables/p2_interval_calibration.csv`
- `results/tables/p2a_key_findings.md`
- `results/figures/p2_demand_cv_comparison.png`
- `results/figures/p2_demand_forecast.png`
- `results/figures/p2_cost_forecast.png`
- `results/figures/p2_elasticity_diagnostics.png`
- `results/figures/p2_markup_response.png`

新增（问题 2B）：
- `src/problem2_optimize.py` —— 问题 2B 全流程脚本（可复现，seed=42）
- `results/tables/p2_demand_cv_predictions.csv`（6×56 有符号滚动残差）
- `results/tables/p2_category_strategy.csv`（42 行主策略）
- `results/tables/p2_profit_sensitivity.csv`
- `results/tables/p2_elasticity_scenarios.csv`
- `results/tables/p2b_key_findings.md`
- `results/figures/p2_optimal_strategy.png`
- `results/figures/p2_profit_surface.png`
- `results/figures/p2_sensitivity.png`

新增（问题 3，R8 基础上 R9 修订）：
- `src/problem3_optimize.py` —— 问题 3 全流程脚本（可复现，seed=42；R9 重建份额波动场景）
- `src/verify_problem3.py` —— 问题 3 独立验收脚本（63 项断言，不重跑 MILP；R9 扩展）
- `results/tables/p3_candidate_audit.csv`（61 候选审计）
- `results/tables/p3_item_demand_inputs.csv`（61 单品需求锚点）
- `results/tables/p3_item_demand_scenarios.csv`（61×56 单品场景需求；R9 含 scenario_id/share_source_date/category/item_share/category_demand/item_demand_ref，份额随场景波动）
- `results/tables/p3_item_cost.csv`（R9 补 item_code 主键）
- `results/tables/p3_item_mref_bounds.csv`（R9 补 item_code 主键）
- `results/tables/p3_item_mi_audit.csv`（R9 新增：每单品补货上界 M_i 审计）
- `results/tables/p3_item_share_diagnostics.csv`（R10 新增：61 行逐单品 56 场景份额诊断）
- `results/tables/p3_item_strategy.csv`（33 行主策略）
- `results/tables/p3_category_coverage.csv`（6 行品类满足率）
- `results/tables/p3_sensitivity.csv`（13 行，R9 加 tau 维度）
- `results/tables/p3_key_findings.md`（R9 重建）
- `results/figures/p3_selected_items.png`
- `results/figures/p3_category_coverage.png`
- `results/figures/p3_profit_composition.png`
- `results/figures/p3_sensitivity.png`
- `results/logs/problem3_run.log`（完整运行日志）

更新：
- `handoff/EXECUTION_REPORT.md`（本文件）

## Command

问题 2A：`python src/problem2_forecast.py`（R6 复跑退出码 0，耗时 49.7 s）。
问题 2B：`python src/problem2_optimize.py`（退出码 0，耗时约 43 s）。
问题 3（R9）：`python -u src/problem3_optimize.py > results/logs/problem3_run.log 2>&1`（R9 正式运行记录求解 runtime 合计 1396 s；全部 13 个敏感性场景求解完成，最终报告总耗时 1464.6 s = 求解 runtime 合计 + 数据/场景/选项构造 68.9 s）。
问题 3 验收（R9）：`python src/verify_problem3.py`（63/63 通过，退出码 0）。
问题 3（R10）：`python -u src/problem3_optimize.py > results/logs/problem3_run.log 2>&1`（修复 NaN 格式化后完整复跑，**退出码 0**；主策略 33 单品、总期望利润 **−934.65 元**、min 满足率 0.9950、status=optimal、MIP gap=9.71e-04；最终报告总耗时 **1605.5 s**，日志 UTF-8 可读、无 Traceback、含 `PROBLEM3_RUN_COMPLETED`）。
问题 3 验收（R10）：`python src/verify_problem3.py`（**89/89 通过，退出码 0**）。

脚本均以 `Path(__file__).parents[1]` 定位根目录，可在任意位置运行。只读 `data/processed/daily_category_sales.csv` 与已冻结 2A 结果表；不使用 2023-07-01 之后信息；不随机打乱时间序列；seed=42。原附件只读，`git diff` 为空。

## Methods

### A. 数据与缺失处理
需求目标 = 品类日 `gross_qty`（退货不进入需求）；`has_record=False` 不作为零需求。规则日频模型（ETS、HistGB）在每个训练折内部用纯过去信息填补缺失日：优先 `t-7`，否则截至 `t-1` 的同星期滚动中位数（最近 8 个）。验证只在 `has_record=True` 评分，`n_skipped`/`skipped_dates` 逐折记录。所有滞后/滚动均先 `shift(1)` 再计算，禁止目标泄漏。

### B. 七日需求预测
- `seasonal_naive_7`：预测 = 7 日前同星期值。
- `ETS`：additive error，阻尼趋势 + 7 日季节项，训练集内拟合，预测截为非负。
- `HistGradientBoostingRegressor`：特征含 lag 1/7/14/28、过去 7/28 日滚动均值与标准差、星期、月份、年度 Fourier(k=1,2)、趋势；7 日逐日递归，每日预测作为后续滞后（不读验证期真实值）。
- 8 个滚动原点（2023-05-05..06-23 每周一个），每折预测未来 7 天，最后一折到 06-30；每折重训。
- 冠军按 8 折合并 RMSE 最小（RMSE 接近 1% 内优先更简单模型，naive<ets<hgboost）。
- 冠军全历史重训预测 2023-07-01..07-07；区间用该品类冠军模型全部滚动验证绝对残差构造（对称区间，半宽取 `|error|` 的 P80/P95，下界截 0），为校准区间而非严格概率分布；每品类/冠军输出同批与 leave-one-fold-out 经验覆盖率（`p2_interval_calibration.csv`）。
- 可追溯性：每个折、每个候选记录 `fit_status`（ok/failed）、`error_type`、`error_msg`（失败时无整段堆栈）；失败候选整体排除冠军选择（8 成功折防护，不能以原模型名承载回退预测、不能获得 is_champion=1）；冠军全历史重训失败即抛出并以非零码退出，不静默换模型。ETS 与 HistGB 同等处理。

### C. 七日批发成本预测
目标 `wholesale_wavg`，比较 seasonal-naive-7 与 ETS，同样 8×7 滚动验证与无泄漏原则；按合并 RMSE 选冠军并预测未来 7 日，输出 80%/95% 经验残差区间。`wholesale_wavg` 为阶段 0 定义：当日有批发价单品按毛销量加权的品类批发成本代理，未来商品组合变化会带来额外误差。

### D. 成本加成与需求响应
`m = avg_unit_price / wholesale_wavg = 1 + markup_ratio`。
- D1 不受约束：每品类单独 OLS `log(gross) ~ 星期哑变量+线性/二次趋势+Fourier(k=1,2)+log(cost)+beta_c·log(m)`，报告 HAC(Newey-West lag=7) 标准误、95% CI、p 值、样本数、R²。
- D2 受约束部分池化：每训练折内以同一组控制变量（含 log(cost)）残差化 `log(gross)` 与 `log(m)`；估计 6 品类斜率并向共同斜率收缩，目标 `sum_c SSE_c + λ·sum_c(beta_c−beta_pool)²`，`beta_pool`/`beta_c` 均限制在 `[-3.0, −0.05]`；λ ∈ {0,1,10,100,1000} 用同一 8 折时间块验证选择。坐标下降闭式迭代求解（凸问题全局最优）。
- FWL 一致性已验证：`beta_ols_resid`（残差化 OLS）与 D1 HAC 估计逐品类相同。

### E. 加成边界与参考加成
每品类输出 m 的 q05/q10/q50/q90/q95（基于全部记录日）、最近 28 个记录日中位 m（m_ref）、平均售价/批发成本描述统计与折扣销量占比。价格搜索将限于 [q10,q90]（[q05,q95] 仅敏感性），本阶段不按边界取最大利润。

## Key numeric findings（详见 `results/tables/p2a_key_findings.md`）

1. **需求七日预测**：冠军模型 花叶/花菜/辣椒=ETS、水根/食用菌=seasonal_naive、茄=HistGB。8 折合并 RMSE 6.3–34.2 kg/日。7 日需求总量 116.7–976.1 kg（花叶 976.1 最高，水根 116.7 最低）。
2. **成本七日预测**：5 品类冠军=ETS、辣椒=seasonal_naive；合并 RMSE 0.25–1.95 元/kg；7-01 预测批发成本 3.34–12.30 元/kg（水根 12.30 最高）。
3. **滚动验证**：需求 144 行（6 品类×8 折×3 模型）、成本 96 行（×2 模型）；全部折 n_valid=7（验证窗内茄类缺失日 2022 年为主，不在窗内）。缺失填补合计 768 缺失日/目标。候选拟合失败计数：需求 0、成本 0（每个 (品类,模型) 8 折全成功，参与冠军选择均有 8 个成功折）。
4. **D1 不受约束弹性（HAC）**：花叶 −0.93（p=5e-4）、水根 −0.90（p=3e-3）、食用菌 −1.31（p=6e-6）显著为负；花菜 −0.73 边际（p=0.06）；茄 −0.04（p=0.89）、辣椒 −0.04（p=0.85）负但不显著，CI 跨越 0。0 个为正、3 个显著为负、3 个负不显著——正/不显著结果如实报告，解释为价格内生性、商品组合与促销共同变化。
5. **D2 受约束弹性**：λ 时间块验证选择 **λ=1000**（验证 RMSE 在 0.366–0.368 间近乎平坦，最池化模型边际最优，反映不受约束弹性噪声大、收缩略占优）。beta_pool = **−0.6068**；各品类受约束弹性全部在 [−3,−0.05]（−0.6007 至 −0.6112），对照不受约束均值 −0.6581。
6. **加成边界**：m 中位数 1.46–1.67；q90 1.63–1.93；q05≥1.27、q95≤2.13 且逐类单调 q05≤q10≤q50≤q90≤q95。m_ref(28 记录日) 1.35–1.69。折扣销量占比 2.7%–9.0%。

## Data quality constraints honored

- `has_record=False` 不作为零需求；验证仅在记录日评分并记录跳过。
- 填补、滞后、滚动全部使用纯过去信息（t-7 / 截至 t-1），训练折内完成，无未来插值与验证期泄漏。
- 预测点值及区间均非负；80% 区间宽度 ≤ 95% 区间宽度。
- 全部 9 张结果表（含 `p2_interval_calibration.csv`）inf=0、NaN=0（正式运行 0 失败；pool 对照行以不受约束均值填充，非 NaN；仅失败候选的指标字段允许 NaN 且必须带 fit_status/error_type）。
- 受约束弹性位于 [-3.0, -0.05]，λ 由时间块验证选择，非手工设定。
- 价格响应仅表述为观察性证据（含内生性/组合/促销共同变化），不作因果弹性；最终价格未按边界取最大利润。
- 未输出补货量与定价策略，未开始问题 3。

## R6 返修记录

- **A. 区间口径**：80%/95% 经验区间从对称绝对残差 P90/P97.5 改为 P80/P95（半宽 = 冠军模型全部滚动验证 `|error|` 的分位数），下界仍截 0。新增 `results/tables/p2_interval_calibration.csv`：每品类/冠军报告 n_resid、q80/q95 与两种经验覆盖率——同批（within，按构造≈80%/95%，口径自检）与 leave-one-fold-out（用其余 7 折求分位数、作用于留出折，样本外校准）。实际 LOO 覆盖率：需求 80%→0.786–0.804、95%→0.929–0.946；成本 80%→0.750–0.804、95%→0.893–0.929。两张预测 CSV/图中区间随之收窄（80% 宽均值 39.92 kg/2.05 元，95% 宽 62.81/2.90），点预测不变。断言全表通过：非负且 `lo95<=lo80<=forecast<=hi80<=hi95`。
- **B. 禁静默回退**：删除 `forecast_one` 的裸 `except Exception: return naive_forecast(...)`。逐折/候选记录 `fit_status`/`error_type`/`error_msg`（失败时仅短消息，无整段堆栈）；失败候选不进入 merged RMSE、整体排除冠军选择，且有显式断言「冠军必须 8 折全成功」；失败模型不能获得 is_champion=1；冠军全历史重训失败直接抛出（非零退出）。正式复跑需求、成本失败计数均为 0，两张 CV 表 fit_status 全部 ok。
- **C. 图形**：`p2_elasticity_diagnostics.png` 第 3 面板改用离散等距横轴，λ={0,1,10,100,1000} 全部可见，标题标注「λ=1000 与 λ=10 仅差 0.000014」；需求/成本预测图改为月级主刻度 + 45° 旋转，六个子图日期标签不再重叠。λ 平坦性与 2B 敏感性要求已写入 `p2a_key_findings.md`。
- **结果变化**：冠军选择（需求 花叶/花菜/辣椒=ETS、水根/食用菌=naive、茄=HistGB；成本 5×ETS+辣椒=naive）、D2 λ=1000、beta_pool=-0.6068、受约束弹性与加成边界全部保持不变；唯一变化是区间宽度（P80/P95 比原 P90/P97.5 更窄）及其覆盖率记录。

## 问题 2B：品类级补货与定价联合优化（`src/problem2_optimize.py`）

### A. 基准需求与价格响应
对品类 c、未来日 t：`D0_ct` = `p2_demand_forecast` 点预测，明确解释为近期基准定价 `m_ref_c` 下的需求锚点（非无条件因果需求）；`c_ct` = `p2_cost_forecast` 点预测；`m_ref_c` = 最近 28 个记录日中位加成；`p_ct = m_ct·c_ct`；需求响应 `D_ct(m,e_s)=max(0, D0_ct+e_s)·(m_ct/m_ref_c)^β_c`。β 用 λ=1000 受约束部分池化弹性（每个品类均在该档）。m 主搜索边界为品类历史 [q10,q90]（[q05,q95] 仅敏感性）。

### B. 需求不确定性场景
按 2A 完全相同的 8 个滚动原点（2023-05-05..06-23 每周一个）重建冠军模型逐日预测，保存**有符号**验证残差 `e=actual−prediction`（`p2_demand_cv_predictions.csv`，6 品类×56=336 行，字段含 cat_code/fold/origin_date/horizon_day/date/model/actual/prediction/signed_residual）。重建的合并 RMSE 与 2A `p2_demand_cv_metrics.csv` 一致（断言 <1e-6），冠军模型逐品类一致。每个未来品类日使用该品类 56 个经验残差等概率叠加（不全用绝对残差，不读未来真值）；残差取全精度，仅写 CSV 时保留 6 位小数。

### C. 损耗与利润模型
损耗率取附件 4 品类平均（百分数转比例）：花叶类 12.83%、花菜类 15.51%、水生根茎类 13.65%、茄类 6.68%、辣椒类 9.24%、食用菌 9.45%（复用 `eda_baseline.read_attachment4`，未用单品损耗率均值替代）。订购量 q_ct，可售量 `A_ct=q_ct·(1−loss_c)`，`S_cts=min(D_cts, A_ct)`，`profit_cts=p_ct·S_cts−c_ct·q_ct`，主目标 `max_{m,q≥0} mean_s(profit_cts)`。日末未售无残值（保守假设，报告已注明）；损耗不再乘入需求，无双扣减。输出期望需求/销量/未满足需求/未售可售量/损耗量 `q·loss`/填充率/供给充足概率/期望利润。

### D. 求解、收敛与基线
- m 主网格 401 等距点（`build_grid` 在界内插入 m_ref），收敛复核加密至 801 点；给定 m 时 q 候选 = {0} ∪ {D_s/(1−loss)} 断点（经验场景目标关于 q 分段线性，全局最优必在断点），向量化枚举取期望利润最大组合。
- 收敛复核：401→801 点，总利润相对变化 0.00e+00（总利润均 4160.94，max|Δm|=max|Δq|=0.00e+00），未超过 0.1% 阈值即停止，最终采用 801 点网格。
- 基线：`m=m_ref`、`q=D0/(1−loss)`，与优化使用完全相同 56 场景、点成本口径 → 2065.17 元；优化 4160.94 元，提升 **+101.48%**。
- 边界命中：**42/42** 品类日最优 m 全部贴 q90（`boundary_hit=1`、`boundary_side='q90'`），如实报告为「给定弹性与搜索范围下的边界解」，不称为无约束最优价格；图中以红点/红短竖标记贴边。
- 断言全部通过：42 行、无重复键、日期完整；q≥0、q(1−loss)≥0、m∈主边界、price=m·cost（4 位舍入容差）、期望利润=price·期望销量−cost·q 复算一致、场景级恒有 sales≤demand 且 sales≤q(1−loss)。

### E. 敏感性与稳健性（`p2_profit_sensitivity.csv`、`p2_elasticity_scenarios.csv`）
每行相对基线为**同口径基线**提升：成本/需求/损耗场景的基线用该场景成本、需求、损耗重算（独立复算验证 cost_lo80 基线 1757.84、hi80 2372.51 与脚本一致）；弹性与边界场景基线不变（m=m_ref 处需求响应 `(m/m_ref)^β≡1` 与 β 无关）。

| 维度 | 场景 | 总利润(元) | 相对同口径基线 | 边界命中 | 平均填充率 |
|---|---|---|---|---|---|
| baseline | m=m_ref,q=D0/(1−loss) | 2065.2 | — | — | 0.873 |
| cost | lo80/point/hi80 | 3537.7/4160.9/4784.2 | +101.2/+101.5/+101.7% | 42/42/42 | 0.810 |
| demand | 0.9×/1.0×/1.1× D0 | 3585.5/4160.9/4740.1 | +112.0/+101.5/+94.1% | 42 | 0.788/0.810/0.827 |
| loss | 0.8×/1.0×/1.2× | 4403.1/4160.9/3907.8 | +86.7/+101.5/+122.8% | 42 | 0.817/0.810/0.801 |
| elasticity | λ=0/10/1000 | 4120.4/4155.5/4160.9 | +99.5/+101.2/+101.5% | 42 | 0.810 |
| elasticity | β±25%（λ=1000 缩放，限幅 [-3,-0.05]） | 4262.3/4062.1 | +106.4/+96.7% | 42 | 0.810 |
| bounds | 主[q10,q90]/扩展[q05,q95] | 4160.9/4768.8 | +101.5/+130.9% | 42 | 0.810/0.822 |

- 成本场景：lo80/hi80 为 2A 成本 80% 经验区间界（约 ±15%，非 0.8/1.2 缩放）；优化与基线同乘成本，相对提升几乎不变（+101.2/+101.5/+101.7%），绝对利润 ±15% 波动。
- 需求 ±10%：总利润 ±~14%（3585.5↔4740.1）；相对提升随需求下降升高（低需求下涨价杠杆相对贡献更大）。
- 损耗 ±20%：总利润 −6.1%/+5.8%（损耗升利润降）；相对提升反向移动（高损耗下基线利润更低）。
- 弹性/λ：λ=0/10/1000 重算后总利润几乎不变（λ=10 与 1000 验证 RMSE 仅差 0.000014），主策略对 λ 选择稳健；β±25% 使总利润 −2.4%/+2.4%，方向符合（需求更弹性→提价收益小）。
- 边界：扩展 [q05,q95] 后总利润升至 4768.8（+14.6%），且**仍 42/42 贴边**（贴 q95），说明贴边结论对边界选择稳健；若进一步放宽价格上限利润仍可更高——再次提示这是边界解而非无约束最优。
- 所有敏感性场景边界命中均为 42/42：涨价倾向在给定弹性与搜索范围下是结构性的，非弹性设定偶然。
- NaN 说明：`p2_profit_sensitivity.csv` 中 baseline 行 `boundary_hits` 为 NaN（基线非优化策略、无边界概念）；`p2_elasticity_scenarios.csv` 中 β±25% 两行 `beta_pool`/`cv_rmse` 为 NaN（缩放场景不重新估计池化弹性与验证 RMSE）。两处均为明确不适用并已在 `p2b_key_findings.md` 解释。其余全表 inf=0、NaN=0。

### F. 主策略概要（`p2_category_strategy.csv`，42 行）
花叶 1476.2 元、辣椒 1255.8 元、花菜 497.6 元、食用菌 372.5 元、水根 314.9 元、茄 243.9 元；平均 m* 1.629–1.925，平均填充率 0.748–0.866。补货量随需求锚点与损耗调整，价格在 q90 处（边界解）。

## 问题 3：单品选择、补货与定价联合决策（`src/problem3_optimize.py`，R9→R10）

> **R10 最终口径**：本节设计为 R9 所建；R10 端到端完整复跑后全部数值已按 R10 更新、以 R10 为准（见 Revision log R10 条目与 `results/logs/problem3_run.log`）：主策略 33 单品、总期望利润 **−934.65 元**、min 满足率 0.9950、32/33 贴边界、status=optimal、MIP gap=9.71e-04、运行总耗时 1605.5 s；新增 `p3_item_share_diagnostics.csv`；验证器 89/89 通过。主/保守候选解释按真实计数修正为「12 个额外单品=最近一周有批发价证据但无销售记录，其中 9 个近 28 营业日零销量、3 个近 28 日有销量；约 720 元差距为候选定义+需求分配的联合敏感性」。

### A. 候选集与需求锚点
- 主候选 61（2023-06-24..06-30 有批发价证据）、保守候选 49（同期有销售证据），保守 ⊆ 主，由附件 1/2/3 重新生成并断言；不按利润或未来销量事后筛选。
- 单品锚点：原始得分 = 平均（近 7 日份额、近 28 日份额、历史同星期六份额）；稀疏品向品类长期份额收缩，权重 λ=n_eff/(n_eff+κ)，κ=5（n_eff=近期有效样本日）；归一后 D_i0=w_norm·D0_c，逐类断言 Σ_i D_i0 = 品类 D0。近 28 营业日 0 销量单品（9 个）收缩后保留 prior 份额（非零需求）。

### B. 需求场景（R9：品类内份额结构波动，修复 R8 份额不变问题）
- **28 营业日份额向量**：仅用预测日（07-01）之前数据，取最近 28 个实际营业日；每（营业日,品类）按候选单品毛销量份额计算；零销量/稀疏品做可解释平滑 `w(i,d)=[sales(i,d)+tau·anchor(i)]/[cat_sales(d)+tau]`，tau=1.0 kg（固定，敏感性见 E），每（日,品类）平滑份额和=1；不以随机噪声代替真实日波动。
- **56 场景配对**：28 个日份额向量各用两次，seed=42 确定性置换与 2B 的 56 个品类有符号残差配对（不取绝对值、不改方向），输出 `share_source_date`（28 个日期每日恰用 2 次）。
- **IPF/raking**：对每品类 56×单品份额做行列比例校准——每场景份额和=1、单品 56 场景平均份额=norm_share 锚点（最大偏差 9.7e-14 ≤1e-6 断言），保留跨日结构波动。
- `item_demand_ref(i,s)=item_share(i,s)·max(0, D0_c+e_cs)`；每品类唯一份额向量数 28（>1，验证器检查）；共 61×56=3416 行。

### C. 成本、参考加成与价格边界（R9 补 M_i 审计）
- 07-01 单品成本 = 06-24..06-30 最近可得批发价（主策略），周中位价用于敏感性；不读 07-01 真实批发价。
- m_ref_i = 近期有销售日中位加成向品类 m_ref 收缩（ν=κ/(κ+n_eff)）；单品 q10/q90（≥30 加成日）否则品类边界，bound_source 标记。
- 价格响应 `D_is(m)=D_is_ref·(m/m_ref_i)^β_c`，β 用 λ=1000 受约束品类弹性（观察性近似，非单品因果弹性）。
- 损耗率取附件 4 单品损耗率（百分数转比例）；可售量 `A=q·(1−loss)`，`S=min(D,A)`，`profit=p·S−c·q`，日末无残值。
- **P1 修复**：`p3_item_cost.csv` / `p3_item_mref_bounds.csv` 写盘前 reset_index()，保留唯一 item_code 主键且覆盖主候选集；每单品补货上界 M_i=max(场景需求 q95/(1−loss), 历史最大日 gross/(1−loss), 2.5) 写入 `p3_item_mi_audit.csv`（无任意常数）。

### D. 决策选项与两阶段 MILP（scipy.optimize.milp / HiGHS）
- 每单品 m 网格 ≥11 点（含 m_lo/m_hi/m_ref_i/2B 品类 07-01 最优 m）；给定 m 时 q 候选集 = {2.5, M_i} ∪ 分位数 ∪ 56 场景断点 `D_is(m)/(1−loss)`（四舍五入 0.1 kg、≥2.5 且 ≤M_i）。主集共 93647 个选项（61 单品，中位 97 个 q 档）；每选项预计算 56 场景期望需求/销量/未满足/损耗量/利润；同一单品最多选 1 个。
- 约束：`27 ≤ Σx ≤ 33`；每单品 `Σ_k x_ik ≤ 1`；q≥2.5（构造即保证）。目标与约束均按 56 场景平均期望。
- 阶段一 `max rho`，约束每品类 `Σ_k ES_ik·x_ik ≥ target_c·rho`（target_c=2B 品类 07-01 期望需求），0≤rho≤1 → **rho\*=1.0000**。
- 阶段二 固定 `rho ≥ rho*−0.005=0.9950`（floor=max(0, rho*−0.005)，约束矩阵含该行），`max 总期望利润` → **−934.65 元**、33 入选、MIP gap=9.71e-04、总 18.4 s、status=optimal。
- 容差与超时：300 s 时限；超时若 HiGHS 返回可行解（`res.x is not None`）则保留并如实报 status=suboptimal + gap；无 incumbent 则报 stage2_no_solution 失败行（solver_status 披露）。不隐藏低质量解。
- 断言：|rho−rho*|≤0.005、27–33 单品、q≥2.5、m∈[m_lo,m_hi]、price=m·cost、损耗率∈[0,0.3]、场景级 sales≤min(D,q(1−loss))。

### E. 敏感性（`p3_sensitivity.csv`，13 行，R9 加 tau 维度）
| 场景 | 候选集 | 数量 | 收缩κ | 平滑τ | 成本 | 弹性 | 入选 | min满足率 | 总利润(元) | 边界命中 | 与主重合 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main_61 | main | 27-33 | 5.0 | 1.00 | last | lambda1000 | 33 | 0.995 | -935 | 32 | 33 |
| conservative_49 | conservative | 27-33 | 5.0 | 1.00 | last | lambda1000 | 33 | 0.995 | -218 | 30 | 27 |
| count_27 | main | 27 | 5.0 | 1.00 | last | lambda1000 | 27 | 0.915 | -640 | 27 | 27 |
| count_30 | main | 30 | 5.0 | 1.00 | last | lambda1000 | 30 | 0.952 | -573 | 28 | 30 |
| count_33 | main | 33 | 5.0 | 1.00 | last | lambda1000 | 33 | 0.995 | -935 | 32 | 33 |
| shrink_low_k2 | main | 27-33 | 2.0 | 1.00 | last | lambda1000 | 33 | 0.995 | -657 | 32 | 31 |
| shrink_high_k15 | main | 27-33 | 15.0 | 1.00 | last | lambda1000 | 33 | 0.995 | -1061 | 32 | 31 |
| cost_weekmedian | main | 27-33 | 5.0 | 1.00 | median | lambda1000 | 33 | 0.995 | -935 | 33 | 33 |
| elasticity_lambda0 | main | 27-33 | 5.0 | 1.00 | last | lambda0 | — | — | — | — | — |
| beta_0.75x | main | 27-33 | 5.0 | 1.00 | last | beta_0.75x | — | — | — | — | — |
| beta_1.25x | main | 27-33 | 5.0 | 1.00 | last | beta_1.25x | 33 | 0.995 | -457 | 32 | 31 |
| tau_low_0.25 | main | 27-33 | 5.0 | 0.25 | last | lambda1000 | 33 | 0.995 | -1014 | 32 | 33 |
| tau_high_4.0 | main | 27-33 | 5.0 | 4.00 | last | lambda1000 | 33 | 0.995 | -698 | 32 | 31 |

注：elasticity_lambda0（λ=0）、beta_0.75x（弹性 0.75×）两场景在 300 s 时限内阶段二未找到可行解，如实记录为失败行（NaN 指标 + solver_status 披露）。

### F. 主策略概要（`p3_item_strategy.csv` 33 行、`p3_category_coverage.csv` 6 行）
入选 33 单品；**总期望利润 −934.65 元**；min 品类满足率 0.9950；价格边界命中 32/33（30 个贴下界 m_lo、2 个贴上界 m_hi）。

| 品类 | 目标(期望需求) | 入选 | 期望销量 | 满足率 | 期望利润(元) |
|---|---|---|---|---|---|
| 花叶类 | 178.4 | 13 | 177.6 | 0.995 | -469.5 |
| 花菜类 | 31.8 | 2 | 31.6 | 0.995 | -243.8 |
| 水生根茎类 | 14.3 | 3 | 14.2 | 0.995 | -95.6 |
| 茄类 | 19.8 | 3 | 19.7 | 0.995 | -17.1 |
| 辣椒类 | 117.3 | 5 | 116.7 | 0.995 | -110.0 |
| 食用菌 | 45.0 | 7 | 44.8 | 0.995 | 1.4 |

- **两阶段口径（P3 修正）**：阶段一得 rho*=1.0000（可达的覆盖上界）；阶段二固定 rho≥rho*−0.005=0.9950 后最大化期望利润，最终各品类满足率≈0.9950（min 0.9950），并非强制 100%。
- **价格策略与 2B 相反**：阶段二解中 30/33 个价格贴历史下界 m_lo（2 个贴上界），与问题 2B 利润优先时 42/42 贴上界 q90 相反——先满足率后利润的词典序目标压低售价以抬需求够到品类填充率。
- **强制入选项**：为达 min 满足率≈0.9950，29/33 个单品期望利润为负（合计 −959.2 元；品类分布 花叶 −469.5、花菜 −243.8、辣椒 −110.0、水根 −95.6、茄 −26.7、食用菌 −13.5），系高成本、高损耗在强补满要求下为保证覆盖而强制选入。
- **覆盖保证代价高（R9 核心发现，R10 数值）**：品类内份额带真实跨日波动后，要求每品类期望满足率 ≥99.5% 使主策略总期望利润转负（−934.65 元）。原因：单品份额不确定时须加大订购量 q 覆盖高份额场景（可售量 q(1−loss) 抬高、日末无残值），同时压低售价抬需求够到填充率。放松覆盖（count_27/30，满足率 91.5%/95.2%）利润升至 −640.25/−573.33 元（仍为负）；更高弹性（beta_1.25x）改善到 −456.96 元。
- **候选集定义与需求分配的联合敏感性**：保守 49（按可售证据圈定）−218.37 元优于主 61 的 −934.65 元（两集选品重合 27/33）。主集比保守集多 12 个单品，定义为最近一周（06-24..06-30）有批发价证据但无销售记录；其中 **9 个**在最近 28 个营业日零销量，另 **3 个**在最近 28 日有销量。比较主集与保守集会同时改变候选范围与品类内需求份额的重新归一，因此约 720 元差距是「候选定义 + 需求分配变化」的联合敏感性，不能解释为单纯增加可选项导致利润下降；主/保守结果均为给定候选集下的事实陈述，不作超出模型证据的因果断言。
- **求解质量**：9/13 场景 status=optimal（gap≈1e-3）；2 个（count_27、shrink_low_k2）300 s 时限未收敛，如实记录 incumbent 与 gap（0.182/0.089），其利润为可行解下界；2 个（elasticity_lambda0、beta_0.75x）阶段二超时无可行解，如实记录失败行。

## Possible issues / unresolved questions

1. λ 验证 RMSE 在 5 档 λ 间差异极小（第 4 位小数），选择 λ=1000 反映"最池化"而非强验证信号；2B 已对 λ=0/10/1000 做敏感性，总利润几乎不变（4120.4/4155.5/4160.9），结论稳健。
2. 茄类、辣椒类不受约束弹性接近 0 且不显著；2B 已用受约束弹性优化并做 λ 与 β±25% 敏感性。
3. ETS 冠军在多数品类上成立，但茄类为 HistGB、水根/食用菌为 seasonal-naive，模型选择存在品类异质性；缺失填补（768 日/目标）仅用于规则日频模型，不进入 naive。
4. `wholesale_wavg` 是销售结构加权代理，2023-07-01 后实际进货组合未知，成本预测存在组合漂移误差。
5. 阶段 0 遗留：10 个闭店日口径、附件 4 损耗率口径等已在 DECISIONS 冻结或留待问题 3。
6. **2B 结构性发现**：主策略 42/42 品类日最优 m 全部贴 q90（扩展边界场景贴 q95），为「给定弹性与搜索范围下的边界解」，非无约束最优——观察性弹性（含内生性/组合/促销共同变化）可能高估真实提价收益，论文须把最优价表述为「在历史 [q10,q90] 与所估弹性下可行的最高加成」而非无条件最优。
7. **模型局限**：利润模型只有加成弹性（无绝对价格水平效应），故成本升降使利润近似同比例变化、相对提升基本不变；日末无残值、单日独立订货（未做整周联合补货）、单品类独立（未做跨品类联合约束）均为保守或简化假设。
8. **问题 3 单品弹性为观察性近似**：用品类 λ=1000 受约束弹性 β_c（−0.60~−0.61）代替单品级弹性，未逐单品估计（样本不足）；单品定价方向仍可信，幅度存在误差，已做 β±25% 敏感性（beta_1.25x −456.96 元；beta_0.75x 本次 300 s 时限阶段二无可行解，如实记录失败行）。
9. **先满足率后利润的词典序目标代价高（R9/R10）**：品类内份额带真实跨日波动后，固定 rho≥rho*−0.005=0.9950 使主策略总期望利润为**负 −934.65 元**（R10 最终运行），29/33 单品期望利润为负、30/33 价格贴下界——这是「严格保证品类 99.5% 以上期望满足率」这一优先级的直接代价（份额不确定 → 须加大订购量覆盖高份额场景、日末无残值，同时压价抬需求）；若允许满足率降至 91–96%（count_27 −640.25 元、count_30 −573.33 元），利润回升但仍为负，论文须如实表述该权衡与 100% 补满口径下 2B 的差异。
10. **候选集定义与需求分配的联合敏感性**：主 61 与保守 49 利润差约 720 元（−934.65 vs −218.37，R10 最终运行）。主集多出的 12 个单品定义为最近一周有批发价证据但无销售记录，其中 9 个在最近 28 个营业日零销量、另 3 个在最近 28 日有销量；比较两集会同时改变候选范围与品类内需求份额的重新归一，故约 720 元差距是「候选定义 + 需求分配变化」的联合敏感性，而非单一「增加可选单品」效应，也不宜由弹性/成本等参数解释；若后续认定应按「可售证据」而非「可采购证据」圈定候选集，主策略需重算（保守集策略已给出）。
11. **4/13 敏感性场景非 optimal（R10 最终运行）**（count_27、shrink_low_k2 为 suboptimal，gap 0.182/0.089，利润为可行解下界；elasticity_lambda0、beta_0.75x 阶段二超时无可行解，如实记录失败行）；其余 9 场景 optimal（gap≈1e-3）。时限内 MILP 求解存在运行间方差（如 elasticity_lambda0 在 R9 失败、R10 第一次运行 solved −1088.56、R10 第二次运行失败），失败/次优行均带 solver_status 披露，未隐藏 incumbent 或失败行。

## Runtime and environment

- 阶段 0：73.8 s；问题 1：23.3 s；问题 2A：50.2 s（R5）、49.7 s（R6 返修）；问题 2B：约 43 s；问题 3（R9）：1464.6 s；问题 3（R10）：1605.5 s（主 MILP 18.4 s，其余为 28 日份额/IPF/选项构造 93647 与 13 场景敏感性；count_27、shrink_low_k2、elasticity_lambda0、beta_0.75x 四个场景耗用 300s 时限）。
- 环境：Windows 10，Python 3.13.5；pandas 2.2.3，numpy 2.1.3，scipy 1.15.3，statsmodels 0.14.4，scikit-learn 1.6.1，matplotlib 3.10.0。
- 无随机过程（除 HistGB 的 seed=42）；结果可复现。
