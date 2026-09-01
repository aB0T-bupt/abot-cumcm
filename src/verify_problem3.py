# 问题 3 独立验证（R10）：逐项核对验收标准（不重跑 MILP，仅重算与断言）
#
# R9 新增检查：份额向量随场景变化、每品类唯一份额向量数>1、share_source_date 覆盖
# 预测日前最近 28 个营业日且每日恰用 2 次、场景份额均值=锚点（<=1e-6）、
# cost/mref 表 item_code 主键完整、M_i 审计表、无未解释 NaN/Inf、
# 主结果满足 MILP 约束并与汇总表/敏感性一致。
# R10 新增检查：逐单品份额诊断表（61 行、主键唯一、七项统计与场景长表重算一致、
# 分位数单调与概率边界、均值落在[min,max]内、锚点偏差<=1e-6、数值有限；不要求
# p05<=mean<=p95，对 share_mean>share_p95 的稀疏右偏单品列诊断清单而非判失败）；
# q_star<=M_qty_upper；候选审计表单品集合与主/保守标记对齐重建集合；运行日志无
# Traceback 且含完成标记。
import sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import problem3_optimize as p3

T = "results/tables"
ok = []

def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

# ---------- 1) 候选集 ----------
inp = p3.load_inputs()
cat_inp = p3.load_category_inputs(inp)
main_set, cons_set = p3.build_candidate_sets(inp)
check("main_candidates=61", len(main_set) == 61, f"{len(main_set)}")
check("conservative_candidates=49", len(cons_set) == 49, f"{len(cons_set)}")
check("cons subset main", cons_set.issubset(main_set))
audit = pd.read_csv(f"{T}/p3_candidate_audit.csv", dtype={"item_code": str, "cat_code": str})
check("candidate_audit=61rows", len(audit) == 61, f"{len(audit)}")

# ---------- 2) 需求锚点 ----------
beta_map = {c: v["beta"] for c, v in cat_inp.items()}
target_c = {c: v["target"] for c, v in cat_inp.items()}
di_csv = pd.read_csv(f"{T}/p3_item_demand_inputs.csv", dtype={"item_code": str, "cat_code": str})
check("demand_inputs=61rows", len(di_csv) == 61, f"{len(di_csv)}")
for c in sorted(cat_inp):
    d0 = cat_inp[c]["d0"]
    s = di_csv.loc[di_csv["cat_code"] == c, "item_demand_anchor"].sum()
    check(f"cat_{c}_anchor_sum=D0", abs(s - d0) < 1e-6, f"sum={s:.4f}")
anchor = dict(zip(di_csv["item_code"], di_csv["norm_share"]))
recent_items = set(di_csv.loc[di_csv["n_eff_days"] > 0, "item_code"])

# ---------- 3) 需求场景：份额结构波动（R9 核心） ----------
sc = pd.read_csv(f"{T}/p3_item_demand_scenarios.csv", dtype={"category": str, "item_code": str})
check("scenarios=61*56rows", len(sc) == 61 * p3.N_SCEN, f"{len(sc)}")
need_cols = {"scenario_id", "share_source_date", "category", "item_code", "item_share",
             "category_demand", "item_demand_ref"}
check("scenario_cols_present", need_cols.issubset(set(sc.columns)), str(set(sc.columns)))
# 3a) 每（品类,场景）份额和=1（误差<=1e-8）
err = float(np.max(np.abs(sc.groupby(["category", "scenario_id"])["item_share"].sum() - 1)))
check("share_sum_per_scenario<=1e-8", err <= 1e-8, f"maxerr={err:.2e}")
# 3b) 每品类唯一份额向量数 > 1（份额并非常数复制）
uniq = p3._scenario_unique_counts(sc, inp)
check("unique_share_vectors>1", all(v > 1 for v in uniq.values()), str(uniq))
# 3c) 有近期销售的单品中至少部分 item_share 标准差 > 0
sd_share = sc.groupby("item_code")["item_share"].std()
n_pos = int((sd_share[sd_share.index.isin(recent_items)] > 1e-9).sum())
check("share_std>0_for_some_recent", n_pos > 0, f"{n_pos}/{len(recent_items)}")
# 3d) share_source_date 覆盖预测日前最近 28 个营业日，每日恰在 2 个场景中使用
last28 = np.sort(p3.trading_days(inp)[p3.trading_days(inp) <= p3.WEEK_END])[-p3.SCEN_SHARE_WINDOW:]
src_dates = set(sc["share_source_date"])
exp_dates = {str(pd.Timestamp(d).date()) for d in last28}
check("share_source_28_days", src_dates == exp_dates, f"{len(src_dates)} dates")
usage = sc.groupby("share_source_date")["scenario_id"].nunique()
check("each_source_date_used_x2", (usage == 2).all(), "all==2")
# 3e) 场景份额均值与锚点偏差 <=1e-6
dev = float(np.max(np.abs(sc.groupby("item_code")["item_share"].mean() - pd.Series(anchor))))
check("share_mean_anchor<=1e-6", dev <= 1e-6, f"maxdev={dev:.2e}")
# 3f) item_demand_ref = item_share * category_demand（舍入容差）
dref_chk = float(np.max(np.abs(sc["item_demand_ref"] - sc["item_share"] * sc["category_demand"])))
check("demand_ref=share*cat_demand", dref_chk < 1e-5, f"max={dref_chk:.2e}")

# ---------- 4) cost / mref / M_i 追溯性（P1） ----------
cost = pd.read_csv(f"{T}/p3_item_cost.csv", dtype={"item_code": str, "cat_code": str})
mref = pd.read_csv(f"{T}/p3_item_mref_bounds.csv", dtype={"item_code": str, "cat_code": str})
check("cost_has_item_code", "item_code" in cost.columns and cost["item_code"].is_unique and len(cost) == 61)
check("cost_covers_main", set(cost["item_code"]) == main_set)
check("mref_has_item_code", "item_code" in mref.columns and mref["item_code"].is_unique and len(mref) == 61)
check("mref_covers_main", set(mref["item_code"]) == main_set)
mi = pd.read_csv(f"{T}/p3_item_mi_audit.csv", dtype={"item_code": str, "cat_code": str})
check("M_audit_unique=61", mi["item_code"].is_unique and len(mi) == 61, f"{len(mi)}")
check("M_audit_covers_main", set(mi["item_code"]) == main_set)
check("M_upper>=2.5", (mi["M_qty_upper"] >= 2.5).all(), f"min={mi['M_qty_upper'].min():.2f}")

# ---------- 5) 主策略 ----------
strat = pd.read_csv(f"{T}/p3_item_strategy.csv", dtype={"item_code": str, "cat_code": str})
check("strategy_27..33", 27 <= len(strat) <= 33, f"{len(strat)}")
check("strategy_unique_items", strat["item_code"].nunique() == len(strat))
check("q>=2.5", (strat["q_star"] >= 2.5).all(), f"min={strat['q_star'].min():.2f}")
check("m_in_bounds", ((strat["m_star"] >= strat["m_lo"] - 1e-9) & (strat["m_star"] <= strat["m_hi"] + 1e-9)).all())
check("price=m*cost", np.allclose(strat["price_star"], strat["m_star"] * strat["cost"], rtol=1e-6))
check("loss_in_0_0.3", (strat["loss"] >= 0).all() and (strat["loss"] <= 0.3).all())
bh = int((np.isclose(strat["m_star"], strat["m_lo"]) | np.isclose(strat["m_star"], strat["m_hi"])).sum())
check("boundary_hits_reported", bh == int(strat["boundary_hit"].sum()), f"{bh}")

# ---------- 6) 主结果逐场景重算（与策略表/敏感性一致） ----------
m0 = strat.set_index("item_code")
scm = sc.merge(strat[["item_code", "m_star", "q_star", "cost", "loss", "m_ref", "beta"]],
               on="item_code", how="inner")
D = scm["item_demand_ref"] * (scm["m_star"] / scm["m_ref"]) ** scm["beta"]
avail = scm["q_star"] * (1 - scm["loss"])
S = np.minimum(D, avail)
check("scenario_sales<=demand", (S <= D + 1e-9).all())
check("scenario_sales<=q(1-loss)", (S <= avail + 1e-9).all())
# 期望销量/需求/利润复算
exp_d = D.groupby(scm["item_code"]).mean().reindex(strat["item_code"]).values
exp_s = S.groupby(scm["item_code"]).mean().reindex(strat["item_code"]).values
price = (strat["m_star"] * strat["cost"]).to_numpy()
re_profit = price * exp_s - strat["cost"].to_numpy() * strat["q_star"].to_numpy()
check("exp_demand_recompute", np.allclose(exp_d, strat["expected_demand"].values, rtol=1e-4), f"maxrel={np.max(np.abs(exp_d/strat['expected_demand'].values-1)):.1e}")
check("exp_sales_recompute", np.allclose(exp_s, strat["expected_sales"].values, rtol=1e-4))
check("exp_profit_recompute", np.allclose(re_profit, strat["expected_profit"].values, rtol=1e-4))
total_profit = float(re_profit.sum())
# 与敏感性主策略行一致
sens = pd.read_csv(f"{T}/p3_sensitivity.csv")
m = sens[sens["scenario"] == "main_61"].iloc[0]
check("profit_matches_sens_main", abs(total_profit - m["total_profit"]) < 0.5, f"{total_profit:.2f} vs {m['total_profit']:.2f}")
check("nsel_matches_sens_main", len(strat) == m["n_selected"], f"{len(strat)} vs {m['n_selected']}")

# ---------- 7) 品类满足率 ----------
cov = pd.read_csv(f"{T}/p3_category_coverage.csv", dtype={"cat_code": str})
for _, r in cov.iterrows():
    c = r["cat_code"]
    es = float(strat.loc[strat["cat_code"] == c, "expected_sales"].sum())
    check(f"cat_{c}_fill_~minfill", abs(es / target_c[c] - m["min_fill"]) < 0.006, f"{es/target_c[c]:.4f}")
check("cov_6rows", len(cov) == 6, f"{len(cov)}")

# ---------- 8) MILP 状态与敏感性 ----------
check("main_status_optimal", m["solver_status"] == "optimal", m["solver_status"])
check("main_gap<0.01", m["mip_gap"] < 0.01, f"{m['mip_gap']:.2e}")
check("main_min_fill_0.995", abs(m["min_fill"] - 0.995) < 0.006, f"{m['min_fill']}")
nonopt = sens[sens["solver_status"] != "optimal"]
ok_status = nonopt["solver_status"].str.startswith(("suboptimal", "stage")).all() if len(nonopt) else True
check("nonoptimal_disclosed", ok_status, f"{len(nonopt)} non-optimal")
check("has_nonoptimal_or_all_optimal", len(nonopt) == len(sens) - int((sens["solver_status"] == "optimal").sum()))
need_sens = {"conservative_49", "count_27", "count_30", "count_33", "shrink_low_k2",
             "shrink_high_k15", "cost_weekmedian", "elasticity_lambda0", "beta_0.75x",
             "beta_1.25x", "tau_low_0.25", "tau_high_4.0"}
check("sensitivity_covers_dims", need_sens.issubset(set(sens["scenario"])), str(set(need_sens) - set(sens["scenario"])))

# ---------- 9) 无 Inf / NaN（失败行 NaN 必须带状态说明） ----------
for f in ["p3_item_strategy", "p3_category_coverage", "p3_item_demand_inputs",
          "p3_item_cost", "p3_item_mref_bounds", "p3_item_mi_audit"]:
    df = pd.read_csv(f"{T}/{f}.csv")
    num = df.select_dtypes(include=np.number)
    n_inf = int(np.isinf(num).sum().sum())
    n_nan = int(num.isna().sum().sum())
    check(f"{f}_no_inf_nan", n_inf == 0 and n_nan == 0, f"inf={n_inf},nan={n_nan}")
# 敏感性表：NaN 仅允许出现在非 optimal（已披露）行，且这些行必须带 solver_status 说明
sens_num_cols = [c for c in sens.columns if c in ("n_selected", "min_fill", "total_profit",
                                                   "boundary_hits", "overlap_with_main") or c.startswith("fill_")]
sens_bad = sens[sens_num_cols].isna().any(axis=1)
nan_ok = (not sens_bad.any()) or (sens.loc[sens_bad, "solver_status"].ne("optimal").all())
check("sens_nan_rows_explained", nan_ok, f"NaN rows={sens.loc[sens_bad, 'scenario'].tolist()}")
check("sens_no_inf", not np.isinf(sens[sens_num_cols].to_numpy()).any())
# 场景表：份额/需求列无 Inf/NaN
check("scenarios_no_inf_nan", not sc[["item_share", "category_demand", "item_demand_ref"]].isna().any().any()
      and not np.isinf(sc[["item_share", "category_demand", "item_demand_ref"]].to_numpy()).any())

# ---------- 10) R10：逐单品份额诊断表（p3_item_share_diagnostics.csv） ----------
diag = pd.read_csv(f"{T}/p3_item_share_diagnostics.csv", dtype={"item_code": str, "cat_code": str})
need_diag_cols = {"item_code", "item_name", "cat_code", "cat_name", "share_mean", "share_std",
                  "share_min", "share_p05", "share_p50", "share_p95", "share_max",
                  "norm_share", "mean_anchor_abs_diff", "n_unique_share"}
diag_num_cols = ["share_mean", "share_std", "share_min", "share_p05", "share_p50",
                 "share_p95", "share_max", "norm_share", "mean_anchor_abs_diff", "n_unique_share"]
check("diag_cols_present", need_diag_cols.issubset(set(diag.columns)),
      f"缺列 {sorted(need_diag_cols - set(diag.columns))}")
check("diag=61rows", len(diag) == 61, f"{len(diag)}")
check("diag_item_code_unique", diag["item_code"].is_unique)
check("diag_covers_main", set(diag["item_code"]) == main_set)
check("diag_no_inf_nan", np.isfinite(diag[diag_num_cols].to_numpy()).all())
# 分位数单调性 + 概率边界（Codex 口径：不要求均值位于 P05–P95 内）
qmat = diag[["share_min", "share_p05", "share_p50", "share_p95", "share_max"]].to_numpy()
in_range = ((qmat >= 0) & (qmat <= 1)).all()
mono = (np.diff(qmat, axis=1) >= 0).all()
check("diag_quantile_order_range", in_range and mono,
      f"range_min={qmat[:,0].min():.4f},range_max={qmat[:,-1].max():.4f}")
check("diag_mean_in_range", (diag["share_min"] <= diag["share_mean"]).all()
      and (diag["share_mean"] <= diag["share_max"]).all())
check("diag_std>=0", (diag["share_std"] >= 0).all())
check("diag_mean_anchor<=1e-6", float(diag["mean_anchor_abs_diff"].max()) <= p3.RAKE_ANCHOR_TOL,
      f"{diag['mean_anchor_abs_diff'].max():.2e}")
# 七项份额统计与 56 场景长表逐单品重算一致（mean/std ddof=1；min/max 直取；p05/p50/p95 同 np.percentile）
g = sc.groupby("item_code")["item_share"]
re_stats = {
    "mean": g.mean().reindex(diag["item_code"]).to_numpy(),
    "std": g.std().reindex(diag["item_code"]).to_numpy(),
    "min": g.min().reindex(diag["item_code"]).to_numpy(),
    "p05": g.apply(lambda x: np.percentile(x, 5)).reindex(diag["item_code"]).to_numpy(),
    "p50": g.apply(lambda x: np.percentile(x, 50)).reindex(diag["item_code"]).to_numpy(),
    "p95": g.apply(lambda x: np.percentile(x, 95)).reindex(diag["item_code"]).to_numpy(),
    "max": g.max().reindex(diag["item_code"]).to_numpy(),
}
for nm, re in re_stats.items():
    check(f"diag_{nm}_recompute",
          np.allclose(re, diag[f"share_{nm}"].to_numpy(), rtol=1e-9, atol=1e-9),
          f"maxrel={np.max(np.abs(re/diag[f'share_{nm}'].to_numpy()-1)):.1e}")
# 稀疏右尾诊断：share_mean > share_p95 的单品（合法右偏，非失败）——与重算口径一致并列出来源日期
rt_mask = re_stats["mean"] > re_stats["p95"]
rt_codes = diag.loc[rt_mask, "item_code"].tolist()
check("diag_rt_consistent",
      list(diag.loc[diag["share_mean"] > diag["share_p95"], "item_code"]) == rt_codes, f"{rt_codes}")
if rt_codes:
    print(f"  [INFO] 稀疏右偏（share_mean>share_p95，合法右偏而非失败）{len(rt_codes)} 个单品：")
    for it in rt_codes:
        p95 = float(diag.loc[diag["item_code"] == it, "share_p95"].iloc[0])
        high = sc[sc["item_code"] == it]
        high = high[high["item_share"] > p95]
        print(f"    - {it}: {len(high)} 个场景份额>P95，来源日期 "
              f"{sorted(high['share_source_date'].astype(str).unique().tolist())}，"
              f"max_share={high['item_share'].max():.4f}")
# norm_share 与需求锚点表一致
anchor_norm = dict(zip(di_csv["item_code"], di_csv["norm_share"]))
chk_norm = float(np.max(np.abs(diag["norm_share"] - diag["item_code"].map(anchor_norm))))
check("diag_norm_share_match_inputs", chk_norm == 0, f"maxdev={chk_norm:.1e}")

# ---------- 11) R10：q_star <= M_qty_upper ----------
Mq = mi.set_index("item_code")["M_qty_upper"]
qs = strat.set_index("item_code")["q_star"]
n_over = int((qs > Mq.reindex(qs.index) + 1e-9).sum())
check("q_star<=M_qty_upper", n_over == 0, f"over={n_over}")

# ---------- 12) R10：候选审计表单品集合与主/保守标记对齐重建集合 ----------
check("audit_items==main_set", set(audit["item_code"]) == main_set)
check("audit_in_main_marks", set(audit.loc[audit["in_main"] == 1, "item_code"]) == main_set)
check("audit_in_conservative_marks", set(audit.loc[audit["in_conservative"] == 1, "item_code"]) == cons_set)
# 每个主候选都应标记 in_main==1；保守集内标记 in_conservative==1 且不在保守集内必须为 0
check("audit_marks_consistent", (audit.loc[audit["item_code"].isin(main_set), "in_main"] == 1).all()
      and (audit.loc[audit["item_code"].isin(cons_set), "in_conservative"] == 1).all()
      and (audit.loc[~audit["item_code"].isin(cons_set), "in_conservative"] == 0).all())

# ---------- 13) R10：运行日志可读性与完成标记 ----------
log = (p3.ROOT / "results" / "logs" / "problem3_run.log")
log_txt = log.read_text(encoding="utf-8", errors="replace")
check("log_no_traceback", "Traceback" not in log_txt)
check("log_has_completion_marker", "PROBLEM3_RUN_COMPLETED" in log_txt)
check("log_has_main_status_gap", ("optimal" in log_txt or "suboptimal" in log_txt) and "MIP gap" in log_txt)

print(f"\n==== PASS {sum(ok)}/{len(ok)} ====")
if not all(ok):
    print("THERE ARE FAILURES!")
    sys.exit(1)
print("ALL CHECKS PASSED.")
