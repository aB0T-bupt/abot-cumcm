# 问题 1 关键结论（p1_key_findings）

说明：相关均为共同观测上的描述性相关；不解释为因果、替代或互补的确定证据。

## A. 品类销量分布

- **花叶类（gross）**：最佳分布 **gamma**，AIC=12442.6，KS 距离=0.030（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。
- **花菜类（gross）**：最佳分布 **gamma**，AIC=9547.1，KS 距离=0.029（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。
- **水生根茎类（gross）**：最佳分布 **gamma**，AIC=9896.7，KS 距离=0.025（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。
- **茄类（gross）**：最佳分布 **gamma**，AIC=8058.8，KS 距离=0.024（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。
- **辣椒类（gross）**：最佳分布 **lognormal**，AIC=11036.2，KS 距离=0.025（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。
- **食用菌（gross）**：最佳分布 **lognormal**，AIC=10840.0，KS 距离=0.025（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。
- 共 6 个品类的 gross 主口径拟合完成；net 稳健口径同表可查。

## B. 时间规律

- 周末相对工作日平均提升率（6 品类均值）**+40.7%**；各品类见 `p1_weekday_indices.csv`（group=weekend_lift）。
- 冬月(1/2/12)平均月指数 1.17，夏月(6/7/8)平均月指数 1.01（见 `p1_month_indices.csv`、`p1_weekday_month_pattern.png`）。
- robust STL(周期 7)：分解仅使用；缺失日按品类插值天数 {'1011010101': 10, '1011010201': 11, '1011010402': 10, '1011010501': 45, '1011010504': 10, '1011010801': 10}（见 `p1_category_trend.png`）。趋势/周周期/季节分量已区分。

## C. 品类间关系

- 品类对中绝对残差 Spearman 最高：**花叶类 × 辣椒类** resid_log1p=0.615（log1p=0.595），共同日 1085（见 `p1_category_correlations.csv`、`p1_category_corr_residual.png`）。
- 按绝对相关变化（delta_abs_spearman = |resid_log1p| − |log1p|）：衰减 10 对、增大 5 对。
  - 绝对相关衰减最明显：**花菜类 × 茄类** log1p=0.235 → resid_log1p=0.053，delta_abs_spearman=-0.1820。
  - 绝对相关增强最明显：**花菜类 × 辣椒类** log1p=0.430 → resid_log1p=0.531，delta_abs_spearman=0.1009。
- Spearman 符号反转对（log1p 与残差符号相反，共 **2 对**；符号反转不单独作为增强/衰减判断，按 delta_abs_spearman 衡量）：
  - 水生根茎类 × 茄类：log1p=-0.193 → resid_log1p=0.100（|相关| 0.193 → 0.100，delta_abs=-0.0937）。
  - 茄类 × 食用菌：log1p=-0.090 → resid_log1p=0.148（|相关| 0.090 → 0.148，delta_abs=0.0574）。
- 残差负相关对数 0；衰减与共同时间因素被控制后的结果一致，提示原相关部分由共同时间规律（星期/趋势/季节）解释，不构成确定因果、替代或互补结论。增强多为原弱相关/负相关在控制共同时间因素后方向转正。

## D. 单品层面

- 有销售单品 246 个；活跃单品（记录日≥180）**89 个**，净销量覆盖 **92.81%**（见 `p1_item_activity.csv`）。
- 前 30 单品毛销量覆盖 **69.52%**（见 `p1_item_corr_top30.png`）。
- 活跃单品两两残差(log1p) Spearman（共同日≥90）共 **2599 对**（见 `p1_item_pair_correlations.csv`）。
- 残差 |Spearman|≥0.5 的单品对 **0 对**；分布见 `p1_item_pair_correlations.csv`。
- 绝对残差相关最高的单品对（`p1_item_pair_correlations.csv`）：
  - 云南生菜(份) × 云南油麦菜(份)（同品类）resid_log1p=0.454，共同日 387。
  - 云南生菜(份) × 菠菜(份)（同品类）resid_log1p=0.435，共同日 338。
  - 金针菇(盒) × 云南油麦菜(份)（跨品类）resid_log1p=0.427，共同日 335。
- 前 30 单品两两中，共同日<90 未纳入的有 **49 对**（`p1_item_corr_top30.png` 中为空白格）。

