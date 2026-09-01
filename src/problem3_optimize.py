# -*- coding: utf-8 -*-
"""问题 3：单品选择、补货与定价联合决策（2023-07-01）

在 2023-06-24..06-30 可售单品（主候选 49、扩展敏感性 61 有价）中选择 27–33 个，
给出逐单品补货量与售价：每个入选单品订购量 >= 2.5 kg，在尽量满足六品类需求的前提下
最大化期望利润。使用可复现 MILP（scipy.optimize.milp / HiGHS）两阶段词典序目标。

R14（候选集证据口径）：主候选改为该周有正销售记录的 49 个单品（题面"可售品种"证据），
同期有批发价证据的 61 个单品降为候选证据口径扩展敏感性（批发价不足以证明可订/可售，
见问题 4 冻结判断）；保留 49 ⊆ 61 且两集均属附件 1 合法单品。

固定 seed=42；只读 2023-06-30 及以前信息；不读 2023-07-01 真实销量/价格/成本。
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
DATA = ROOT / "data" / "processed"
sys.path.insert(0, str(SRC))

# Windows 重定向日志（`*> results/logs/*.log`）时保证 UTF-8 可读，满足"一条命令复现"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from eda_baseline import read_attachment1, read_attachment2, read_attachment3, read_attachment4, setup_matplotlib
from problem2_forecast import final_pooled

SEED = 42
TARGET_DATE = pd.Timestamp("2023-07-01")
WEEK_START = pd.Timestamp("2023-06-24")
WEEK_END = pd.Timestamp("2023-06-30")
N_SCEN = 56
KAPPA_DEF = 5.0            # 主策略份额收缩强度（中）
KAPPA_LOW, KAPPA_HIGH = 2.0, 15.0
KAPPA_MREF = 5.0           # 单品 m_ref 向品类 m_ref 收缩强度
SCEN_SHARE_WINDOW = 28     # 品类内份额波动窗口：预测日前最近 28 个实际营业日
TAU_DEF = 1.0              # 份额平滑伪计数（kg）：w(i,d)=[sales+tau·anchor]/[cat_sales+tau]
TAU_LOW, TAU_HIGH = 0.25, 4.0
RAKE_MAX_ITER = 500
RAKE_TOL = 1e-9
RAKE_ANCHOR_TOL = 1e-6     # 单品 56 场景平均份额与锚点最大偏差
BOUND_MIN_MARKUP_DAYS = 30 # 单品边界：充足历史标记天数阈值
M_GRID_N = 11              # m 网格点数（至少 11）
Q_ROUND = 1                # q 断点去重舍入（kg）
ELAST_BOUNDS = (-3.0, -0.05)
MIP_REL_GAP = 1e-3
MIP_TIME_LIMIT = 300.0


# ----------------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------------
def load_inputs() -> dict:
    att1 = read_attachment1()
    att2 = read_attachment2()
    att3 = read_attachment3()
    cat_loss, item_loss = read_attachment4()
    item_loss["loss"] = item_loss["loss_rate_pct"] / 100.0

    item_sales = pd.read_csv(
        DATA / "daily_item_sales.csv",
        dtype={"item_code": str, "cat_code": str},
        parse_dates=["sale_date"],
    )
    cat_sales = pd.read_csv(
        DATA / "daily_category_sales.csv",
        dtype={"cat_code": str},
        parse_dates=["sale_date"],
    )
    # 2B 07-01 品类策略（需求锚点、成本、m_ref、β、最优加成、期望需求）
    s2b = pd.read_csv(TABLES / "p2_category_strategy.csv", dtype={"cat_code": str})
    s2b = s2b[s2b["date"] == "2023-07-01"].set_index("cat_code")
    # 2B 品类有符号残差（6×56）
    resid = pd.read_csv(TABLES / "p2_demand_cv_predictions.csv", dtype={"cat_code": str})
    # 2A 品类受约束弹性（λ=1000）
    el = pd.read_csv(TABLES / "p2_constrained_elasticity.csv", dtype={"cat_code": str})
    # 2A 品类加成边界
    mb = pd.read_csv(TABLES / "p2_markup_bounds.csv", dtype={"cat_code": str})

    cat_name = att1.set_index("cat_code")["cat_name"].drop_duplicates()
    item_name = att1.set_index("item_code")["item_name"]
    item_cat = att1.set_index("item_code")["cat_code"]
    return dict(
        att1=att1, att2=att2, att3=att3, item_loss=item_loss.set_index("item_code"),
        item_sales=item_sales, cat_sales=cat_sales, s2b=s2b, resid=resid,
        el=el, mb=mb, cat_name=cat_name, item_name=item_name, item_cat=item_cat,
    )


def load_category_inputs(inp: dict) -> dict:
    """每个品类的 07-01 输入：D0、target（期望需求）、成本、m_ref、β、2B 最优 m、残差。"""
    s2b, resid, el = inp["s2b"], inp["resid"], inp["el"]
    beta_c = {}
    for code in s2b.index:
        b = float(el.loc[(el["cat_code"] == code) & (el["row_type"] == "category"), "beta_constrained"].iloc[0])
        beta_c[code] = b
    out = {}
    for code in s2b.index:
        out[code] = {
            "d0": float(s2b.loc[code, "D0"]),
            "target": float(s2b.loc[code, "expected_demand"]),   # 2B 07-01 期望需求
            "cost": float(s2b.loc[code, "cost"]),
            "m_ref": float(s2b.loc[code, "m_ref"]),
            "m_star_2b": float(s2b.loc[code, "m_star"]),
            "m_lo_2b": float(s2b.loc[code, "m_lo"]),
            "m_hi_2b": float(s2b.loc[code, "m_hi"]),
            "beta": beta_c[code],
            "resid": resid[resid["cat_code"] == code]["signed_residual"].to_numpy(float),
        }
        assert len(out[code]["resid"]) == N_SCEN, code
    return out


# ----------------------------------------------------------------------------
# 候选集（由附件证据重新生成并断言数量）
# ----------------------------------------------------------------------------
def build_candidate_sets(inp: dict):
    """R14：主候选 = 该周（06-24..06-30）有正销售记录的 49 个单品（题面"可售品种"证据）；
    扩展候选 = 同期至少出现一次批发价的 61 个单品（价格可见，不代表可订/可售，仅作敏感性）。
    断言：主 49 ⊆ 扩展 61，且两集均属附件 1 合法单品。
    """
    att3, att2 = inp["att3"], inp["att2"]
    sk = (att2["sale_date"] >= WEEK_START) & (att2["sale_date"] <= WEEK_END) & (att2["qty_kg"] > 0)
    main = set(att2.loc[sk, "item_code"].unique())
    wk = (att3["price_date"] >= WEEK_START) & (att3["price_date"] <= WEEK_END)
    ext = set(att3.loc[wk, "item_code"].unique())
    assert len(main) == 49, f"主候选集 {len(main)} != 49"
    assert len(ext) == 61, f"扩展候选集 {len(ext)} != 61"
    assert main.issubset(ext)
    assert ext.issubset(set(inp["att1"]["item_code"]))
    return main, ext


def build_candidate_audit(inp: dict, main: set, ext: set) -> pd.DataFrame:
    """R15：候选审计表标记 in_main（销售证据主候选）与 in_extended（有价扩展候选）。

    R15 修复：销售日统计对全部 61 个候选（main|ext）统计正销量天数，不再只筛主集。
    """
    att3, att2 = inp["att3"], inp["att2"]
    item_sales = inp["item_sales"]
    wk = (att3["price_date"] >= WEEK_START) & (att3["price_date"] <= WEEK_END)
    wh_days = att3.loc[wk].groupby("item_code")["price_date"].nunique()
    wh_last = att3.loc[wk].sort_values("price_date").groupby("item_code")["price_date"].last()
    d7 = set(pd.date_range(WEEK_START, WEEK_END, freq="D"))
    d28 = set(pd.date_range(pd.Timestamp("2023-06-03"), WEEK_END, freq="D"))
    sd = item_sales[item_sales["item_code"].isin(main | ext) & item_sales["gross_qty"] > 0]
    sd7 = sd[sd["sale_date"].isin(d7)].groupby("item_code")["sale_date"].nunique()
    sd28 = sd[sd["sale_date"].isin(d28)].groupby("item_code")["sale_date"].nunique()
    mkd = item_sales[item_sales["markup_ratio"].notna()].groupby("item_code")["sale_date"].nunique()

    rows = []
    for it in sorted(main | ext):
        rows.append({
            "item_code": it, "item_name": inp["item_name"].get(it, ""),
            "cat_code": inp["item_cat"].get(it, ""), "cat_name": inp["cat_name"].get(inp["item_cat"].get(it, ""), ""),
            "in_main": int(it in main), "in_extended": int(it in ext),
            "wholesale_days_week": int(wh_days.get(it, 0)),
            "wholesale_last_date": str(wh_last.get(it, pd.NaT).date()) if it in wh_last.index else "",
            "sales_days_7": int(sd7.get(it, 0)), "sales_days_28": int(sd28.get(it, 0)),
            "markup_days_total": int(mkd.get(it, 0)),
        })
    df = pd.DataFrame(rows).sort_values(["in_main", "item_code"], ascending=[False, True]).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# 单品需求锚点与场景
# ----------------------------------------------------------------------------
def category_gross_series(inp: dict) -> pd.Series:
    """品类日毛销量，索引 sale_date。"""
    cs = inp["cat_sales"]
    return cs.groupby("sale_date")["gross_qty"].sum()


def trading_days(inp: dict) -> np.ndarray:
    cs = inp["cat_sales"]
    days = np.sort(cs.loc[cs["store_open"], "sale_date"].unique())
    return days


def build_demand_anchors(inp: dict, cat_inp: dict, items: set, kappa: float) -> tuple[pd.DataFrame, dict]:
    """构造单品 07-01 基准需求权重并协调到品类 D0。

    原始得分 = 平均(最近 7 日份额 s7、最近 28 日份额 s28、历史同星期份额 swd)；
    稀疏单品（n_eff 小）向品类长期份额 prior 收缩，收缩权重 λ = n_eff/(n_eff+κ)；
    收缩后按品类归一，D_i0 = w_norm_i · D0_c，断言 Σ D_i0 = D0_c。
    返回 (demand_inputs DataFrame, {item_code: D0_i})。
    """
    item_sales = inp["item_sales"]
    days = trading_days(inp)
    win7 = set(days[days <= WEEK_END][-7:])
    win28 = set(days[days <= WEEK_END][-28:])

    # 品类长期份额先验（全部历史至 06-30）
    isd = item_sales[item_sales["item_code"].isin(items) & (item_sales["sale_date"] <= WEEK_END)]
    cat_gross = isd.groupby("cat_code")["gross_qty"].sum()
    it_gross = isd.groupby("item_code")["gross_qty"].sum()
    prior = {it: it_gross[it] / cat_gross[inp["item_cat"][it]] for it in items}

    # 各窗口品类毛销量（候选集内）
    def cat_sum(win):
        w = isd[isd["sale_date"].isin(win)]
        return w.groupby("cat_code")["gross_qty"].sum()

    c7, c28 = cat_sum(win7), cat_sum(win28)
    sat_mask = isd["sale_date"].dt.dayofweek == 5
    sat_cat = isd[sat_mask].groupby("cat_code")["gross_qty"].sum()

    rows = []
    anchor = {}
    for it in items:
        c = inp["item_cat"][it]
        gi = isd[isd["item_code"] == it]
        g7 = gi[gi["sale_date"].isin(win7)]["gross_qty"].sum()
        g28 = gi[gi["sale_date"].isin(win28)]["gross_qty"].sum()
        gswd = gi[gi["sale_date"].dt.dayofweek == 5]["gross_qty"].sum()
        s7 = g7 / c7[c] if c7.get(c, 0) > 0 else 0.0
        s28 = g28 / c28[c] if c28.get(c, 0) > 0 else 0.0
        swd = gswd / sat_cat[c] if sat_cat.get(c, 0) > 0 else 0.0
        n_eff = int((gi[gi["sale_date"].isin(win28)]["gross_qty"] > 0).sum())
        raw = float(np.mean([s7, s28, swd]))
        lam = n_eff / (n_eff + kappa) if n_eff > 0 else 0.0
        shrunk = lam * raw + (1.0 - lam) * prior[it]
        rows.append({
            "item_code": it, "item_name": inp["item_name"][it],
            "cat_code": c, "cat_name": inp["cat_name"][c],
            "s7_share": round(s7, 6), "s28_share": round(s28, 6), "swd_share": round(swd, 6),
            "prior_share": round(prior[it], 6), "raw_score": round(raw, 6),
            "n_eff_days": n_eff, "shrink_weight": round(lam, 6),
            "shrunk_share": round(shrunk, 6),
        })
        anchor[it] = shrunk

    df = pd.DataFrame(rows)
    # 品类内归一
    df["norm_share"] = df.groupby("cat_code")["shrunk_share"].transform(
        lambda s: s / s.sum() if s.sum() > 0 else 1.0 / len(s))
    df["category_d0"] = df["cat_code"].map({c: v["d0"] for c, v in cat_inp.items()})
    df["item_demand_anchor"] = df["norm_share"] * df["category_d0"]
    # 断言：单品基准需求之和 == 品类 D0
    sums = df.groupby("cat_code")["item_demand_anchor"].sum()
    for c, v in cat_inp.items():
        assert np.isclose(sums.get(c, 0.0), v["d0"], rtol=1e-6, atol=1e-6), (c, sums.get(c, 0.0), v["d0"])
    anchor_norm = dict(zip(df["item_code"], df["norm_share"]))
    return df, anchor_norm


def rake_matrix(M: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """行列比例校准（IPF/raking）：每场景份额和=1，每单品 56 场景平均份额=锚点。

    M: (n_items, n_scen) 非负份额矩阵；anchor: (n_items,) 品类内锚点（和为 1）。
    迭代：列归一（每场景和为 1）→ 行缩放（单品均值=锚点）；约束一致则收敛。
    """
    M = M.astype(float).copy()
    n_items, n_scen = M.shape
    assert len(anchor) == n_items
    assert np.isclose(anchor.sum(), 1.0), "锚点品类内和 != 1"
    for _ in range(RAKE_MAX_ITER):
        col = M.sum(axis=0)
        M /= np.maximum(col, 1e-300)[np.newaxis, :]
        row_mean = M.mean(axis=1)
        f = np.where(anchor > 1e-12, anchor / np.maximum(row_mean, 1e-300), 1.0)
        M *= f[:, np.newaxis]
        if (np.max(np.abs(M.sum(axis=0) - 1.0)) < RAKE_TOL
                and np.max(np.abs(M.mean(axis=1) - anchor)) < RAKE_TOL):
            break
    dev = float(np.max(np.abs(M.mean(axis=1) - anchor)))
    assert dev <= RAKE_ANCHOR_TOL, f"raking 未收敛到锚点（max|Δ|={dev:.2e}）"
    return M


def build_demand_scenarios(inp: dict, cat_inp: dict, items: set, anchor_norm: dict,
                           tau: float = TAU_DEF, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """R9：品类内份额带真实跨日结构波动的需求场景。

    1. 仅用预测日（07-01）之前数据，取最近 28 个实际营业日；
    2. 每（营业日,品类）按候选单品毛销量计算份额，零销量/稀疏品做可解释平滑：
       w(i,d) = [sales(i,d) + tau·anchor_norm(i)] / [category_sales(d) + tau]，tau>0 固定；
       每（日,品类）平滑份额和=1；不以随机噪声代替真实日波动；
    3. 28 个日份额向量各用两次组成 56 个份额场景，seed=42 确定性置换与 56 个品类
       有符号残差（问题 2B，不取绝对值、不改方向）配对，输出 share_source_date；
    4. 每品类对 56×单品份额做 IPF/raking：每场景份额和=1，单品 56 场景平均份额=
       norm_share 锚点（≤1e-6），保留跨日结构波动；
    5. item_demand_ref(i,s) = item_share(i,s) · max(0, D0_c + e_cs)。

    返回 (长表 DataFrame, {item_code: np.ndarray(56) 全精度 item_demand_ref})。
    """
    item_sales = inp["item_sales"]
    days = trading_days(inp)
    last28 = np.sort(days[days <= WEEK_END])[-SCEN_SHARE_WINDOW:]
    assert len(last28) == SCEN_SHARE_WINDOW, f"最近营业日不足 {SCEN_SHARE_WINDOW}：{len(last28)}"

    items_by_cat = defaultdict(list)
    for it in sorted(items):
        items_by_cat[inp["item_cat"][it]].append(it)

    isd = item_sales[item_sales["item_code"].isin(items) & (item_sales["sale_date"] <= WEEK_END)]
    sub = isd[isd["sale_date"].isin(set(last28))]
    pivot = sub.groupby(["sale_date", "item_code"])["gross_qty"].sum().unstack(fill_value=0.0)
    pivot = pivot.reindex(columns=sorted(items), fill_value=0.0)

    # 平滑份额 w(i,d)
    sm = {}
    for d in last28:
        if d in pivot.index:
            row = {it: float(pivot.loc[d, it]) for it in pivot.columns}
        else:
            row = {it: 0.0 for it in items}          # 该营业日无候选单品销售 → 用锚点
        for it in items:
            c = inp["item_cat"][it]
            csales = sum(row[i2] for i2 in items_by_cat[c])
            sm[(d, it)] = (row[it] + tau * anchor_norm[it]) / (csales + tau) if (csales + tau) > 0 else 0.0

    # 56 个份额场景：28 日各两次，确定性置换
    rng = np.random.default_rng(seed)
    slots = list(last28) * 2
    order = rng.permutation(len(slots)).tolist()
    scen_days = [slots[i] for i in order]            # 场景 s（0-based）-> 来源日期
    usage = pd.Series(scen_days).value_counts()
    used_dates = set(pd.DatetimeIndex(usage.index))
    src_dates = set(pd.DatetimeIndex(last28))
    assert used_dates == src_dates and (usage == 2).all(), "来源日期覆盖/使用次数异常"

    # 每品类 raking
    raked = {}
    for c, its in items_by_cat.items():
        n = len(its)
        M = np.zeros((n, N_SCEN))
        for s, d in enumerate(scen_days):
            for r, it in enumerate(its):
                M[r, s] = sm[(d, it)]
        anch = np.array([anchor_norm[it] for it in its])
        Mr = rake_matrix(M, anch)
        for r, it in enumerate(its):
            raked[it] = Mr[r, :]

    # 长表 + 全精度 D_ref
    rows = []
    D_ref = {}
    for it in sorted(items):
        c = inp["item_cat"][it]
        D_cs = np.maximum(0.0, cat_inp[c]["d0"] + cat_inp[c]["resid"])
        arr = np.empty(N_SCEN)
        for s in range(N_SCEN):
            sh = float(raked[it][s])
            dref = sh * D_cs[s]
            arr[s] = dref
            rows.append({
                "scenario_id": s + 1, "share_source_date": str(pd.Timestamp(scen_days[s]).date()),
                "category": c, "item_code": it, "item_share": round(sh, 12),
                "category_demand": round(float(D_cs[s]), 6),
                "item_demand_ref": round(float(dref), 6),
            })
        D_ref[it] = arr
    df = pd.DataFrame(rows)
    chk = df.groupby(["category", "scenario_id"])["item_share"].sum()
    assert np.allclose(chk, 1.0, atol=1e-8), "场景品类内份额和 != 1"
    mn = df.groupby("item_code")["item_share"].mean()
    for it in items:
        assert abs(mn[it] - anchor_norm[it]) <= RAKE_ANCHOR_TOL, (it, mn[it], anchor_norm[it])
    return df, D_ref


def build_share_diagnostics(scenarios: pd.DataFrame, demand_inputs: pd.DataFrame) -> pd.DataFrame:
    """逐单品 56 场景份额诊断（R10，p3_item_share_diagnostics.csv）。

    由场景长表按 item_code 程序化重算 share_mean/share_std/share_min/share_p05/share_p50/
    share_p95/share_max 与 n_unique_share（56 场景中该单品出现的唯一份额值数），并对照
    需求锚点表的 norm_share。

    校验口径（Codex 修正）：均值是对数值大小敏感的一阶矩，P05/P95 按排序位置定义，
    对稀疏强右偏的有限样本，均值完全可能落在 P95 之上（合法统计现象，非计算错误），
    因此不要求 share_p05 ≤ share_mean ≤ share_p95，改为：
      - 0 <= min <= P05 <= P50 <= P95 <= max <= 1；
      - min <= mean <= max；std >= 0；
      - 行数=主候选单品数（R14 起为 49）、item_code 唯一、数值有限、锚点误差 <=1e-6。
    share_mean > share_p95 的单品由 right_tail_share_items 单独列为右尾诊断披露。
    """
    g = scenarios.groupby("item_code")["item_share"]
    stats = pd.DataFrame({
        "share_mean": g.mean(),
        "share_std": g.std(),                        # 默认 ddof=1，与验证器重算一致
        "share_min": g.min(),
        "share_p05": g.apply(lambda x: np.percentile(x, 5)),
        "share_p50": g.apply(lambda x: np.percentile(x, 50)),
        "share_p95": g.apply(lambda x: np.percentile(x, 95)),
        "share_max": g.max(),
        "n_unique_share": g.nunique(),
    })
    di = demand_inputs.set_index("item_code")
    out = stats.join(di[["item_name", "cat_code", "cat_name", "norm_share"]], how="left")
    out["mean_anchor_abs_diff"] = (out["share_mean"] - out["norm_share"]).abs()
    out = out.reset_index().sort_values(["cat_code", "item_code"]).reset_index(drop=True)
    out = out[["item_code", "item_name", "cat_code", "cat_name", "share_mean", "share_std",
               "share_min", "share_p05", "share_p50", "share_p95", "share_max",
               "norm_share", "mean_anchor_abs_diff", "n_unique_share"]]
    num_cols = ["share_mean", "share_std", "share_min", "share_p05", "share_p50",
                "share_p95", "share_max", "norm_share", "mean_anchor_abs_diff"]
    assert len(out) == scenarios["item_code"].nunique() == len(set(scenarios["item_code"])), len(out)
    assert out["item_code"].is_unique
    assert np.isfinite(out[num_cols].to_numpy()).all()
    qs = out[["share_min", "share_p05", "share_p50", "share_p95", "share_max"]].to_numpy()
    assert (qs >= 0).all() and (qs <= 1).all(), "份额超出概率边界"
    assert (np.diff(qs, axis=1) >= 0).all(), "分位数不单调（min<=P05<=P50<=P95<=max）"
    assert (out["share_min"] <= out["share_mean"]).all() and (out["share_mean"] <= out["share_max"]).all()
    assert (out["share_std"] >= 0).all()
    assert out["mean_anchor_abs_diff"].max() <= RAKE_ANCHOR_TOL, out["mean_anchor_abs_diff"].max()
    return out


def right_tail_share_items(scenarios: pd.DataFrame, diag: pd.DataFrame) -> pd.DataFrame:
    """share_mean > share_p95 的稀疏右偏单品诊断清单（R10，合法右偏披露）。

    对每个此类单品，统计 56 场景中份额高于其 P95 的场景数，以及这些高份额场景的
    来源日期（去重、升序）。返回空 DataFrame 表示无此类单品。
    """
    rows = []
    sel = diag[diag["share_mean"] > diag["share_p95"]]
    for it in sel["item_code"]:
        p95 = float(diag.loc[diag["item_code"] == it, "share_p95"].iloc[0])
        sub = scenarios[scenarios["item_code"] == it]
        high = sub[sub["item_share"] > p95]
        rows.append({
            "item_code": it,
            "cat_code": str(diag.loc[diag["item_code"] == it, "cat_code"].iloc[0]),
            "n_scenarios_above_p95": int(len(high)),
            "source_dates": ";".join(sorted(high["share_source_date"].astype(str).unique().tolist())),
            "max_share": float(high["item_share"].max()) if len(high) else np.nan,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 单品成本、参考加成与价格边界
# ----------------------------------------------------------------------------
def build_item_cost(inp: dict, items: set) -> pd.DataFrame:
    """2023-07-01 单品成本 = 2023-06-24..06-30 最近可得批发价；同时输出该周中位价。"""
    att3 = inp["att3"]
    wk = att3[(att3["price_date"] >= WEEK_START) & (att3["price_date"] <= WEEK_END)]
    wk = wk[wk["item_code"].isin(items)]
    last = wk.sort_values("price_date").groupby("item_code").last()["wholesale_price"]
    med = wk.groupby("item_code")["wholesale_price"].median()
    rows = []
    for it in sorted(items):
        c_last = float(last[it]); c_med = float(med[it])
        rows.append({
            "item_code": it, "item_name": inp["item_name"][it],
            "cat_code": inp["item_cat"][it], "cat_name": inp["cat_name"][inp["item_cat"][it]],
            "cost_last": round(c_last, 4), "cost_week_median": round(c_med, 4),
            "cost_mode_last_date": str(wk[wk["item_code"] == it]["price_date"].max().date()),
            "wholesale_days_week": int((wk["item_code"] == it).sum()),
        })
    return pd.DataFrame(rows).set_index("item_code")


def build_mref_bounds(inp: dict, cat_inp: dict, items: set, cost_df: pd.DataFrame,
                      kappa_m: float = KAPPA_MREF) -> pd.DataFrame:
    """单品参考加成 m_ref_i（近期中位加成向品类 m_ref 收缩）与价格边界。

    单品边界：markup 记录日 >=30 用单品 q10/q90；否则用品类边界（bound_source 标记）。
    """
    item_sales = inp["item_sales"]
    days = trading_days(inp)
    win28 = set(days[days <= WEEK_END][-28:])
    rows = []
    for it in sorted(items):
        c = inp["item_cat"][it]
        gi = item_sales[(item_sales["item_code"] == it) & item_sales["markup_ratio"].notna()]
        m = (1.0 + gi["markup_ratio"]).to_numpy()
        recent = gi[gi["sale_date"].isin(win28)]
        m_rec = (1.0 + recent["markup_ratio"]).to_numpy()
        n_recent = len(m_rec)
        n_total = len(m)
        # 近期不足则向更早历史扩展
        if n_recent >= 5:
            m_emp = float(np.median(m_rec)); n_eff = n_recent
        elif n_total >= 5:
            m_emp = float(np.median(m)); n_eff = n_total
        else:
            m_emp = float(cat_inp[c]["m_ref"]); n_eff = 0
        nu = kappa_m / (kappa_m + n_eff) if n_eff > 0 else 1.0
        m_ref = (1.0 - nu) * m_emp + nu * cat_inp[c]["m_ref"]

        if n_total >= BOUND_MIN_MARKUP_DAYS:
            lo, hi = float(np.percentile(m, 10)), float(np.percentile(m, 90))
            bsrc = "item"
        else:
            lo, hi = cat_inp[c]["m_lo_2b"], cat_inp[c]["m_hi_2b"]
            bsrc = "category"
        # m_ref 落在边界内（含轻度外溢时收拢）
        lo, hi = min(lo, hi), max(lo, hi)
        if not (lo <= m_ref <= hi):
            m_ref = float(np.clip(m_ref, lo, hi))
        rows.append({
            "item_code": it, "item_name": inp["item_name"][it],
            "cat_code": c, "cat_name": inp["cat_name"][c],
            "m_ref_emp": round(m_emp, 4), "m_ref_shrink_weight": round(nu, 4),
            "n_markup_eff": n_eff, "n_markup_total": n_total,
            "m_ref": round(m_ref, 4), "m_lo": round(lo, 4), "m_hi": round(hi, 4),
            "bound_source": bsrc,
        })
    return pd.DataFrame(rows).set_index("item_code")


def build_item_data(inp: dict, cat_inp: dict, items: set, kappa: float, cost_mode: str,
                    beta_map: dict, kappa_m: float = KAPPA_MREF, tau: float = TAU_DEF):
    """组装单品级全部输入，返回 (demand_inputs, scenarios, cost, mref, item_meta)。"""
    demand_inputs, anchor_norm = build_demand_anchors(inp, cat_inp, items, kappa)
    scenarios, D_ref = build_demand_scenarios(inp, cat_inp, items, anchor_norm, tau=tau)
    cost_df = build_item_cost(inp, items)
    mref_df = build_mref_bounds(inp, cat_inp, items, cost_df, kappa_m)
    # 单品 meta：成本、m_ref、边界、β、损耗、56 场景需求
    item_meta = {}
    for it in items:
        c = inp["item_cat"][it]
        loss = float(inp["item_loss"].loc[it, "loss"])
        cst = float(cost_df.loc[it, "cost_last" if cost_mode == "last" else "cost_week_median"])
        item_meta[it] = {
            "cat": c, "name": inp["item_name"][it],
            "c": cst, "loss": loss,
            "m_ref": float(mref_df.loc[it, "m_ref"]),
            "m_lo": float(mref_df.loc[it, "m_lo"]), "m_hi": float(mref_df.loc[it, "m_hi"]),
            "bound_source": mref_df.loc[it, "bound_source"],
            "beta": beta_map[c], "w_norm": anchor_norm[it],
            "D_ref": D_ref[it], "tau": tau,
            "d0_c": cat_inp[c]["d0"], "resid_c": cat_inp[c]["resid"],
        }
    return demand_inputs, scenarios, cost_df, mref_df, item_meta


# ----------------------------------------------------------------------------
# 决策选项构造
# ----------------------------------------------------------------------------
def M_upper_bound(mi: dict, hist_max_day: float) -> float:
    """单品补货上界 M_i：max(场景需求 q95/(1-loss), 历史最大日 gross/(1-loss), 2.5)。

    全部来自需求证据（场景上分位 + 历史日销售上界），无任意常数。
    """
    D_ref = mi["D_ref"]
    return max(float(np.quantile(D_ref / (1.0 - mi["loss"]), 0.95)),
               hist_max_day / (1.0 - mi["loss"]),
               2.5)


def build_M_audit(item_meta: dict, historical_max: dict) -> pd.DataFrame:
    """每单品补货上界 M_i 审计表（可追溯：q95 需求上分位 + 历史日最大 gross）。"""
    rows = []
    for it, mi in item_meta.items():
        D_ref = mi["D_ref"]
        q95 = float(np.quantile(D_ref / (1.0 - mi["loss"]), 0.95))
        hmax = float(historical_max.get(it, 0.0))
        hcomp = hmax / (1.0 - mi["loss"])
        rows.append({
            "item_code": it, "item_name": mi["name"], "cat_code": mi["cat"],
            "M_qty_upper": round(max(q95, hcomp, 2.5), 4),
            "q95_demand_over_1minusloss": round(q95, 4),
            "hist_max_daily_over_1minusloss": round(hcomp, 4),
            "loss": round(mi["loss"], 4),
        })
    return pd.DataFrame(rows).sort_values(["cat_code", "item_code"]).reset_index(drop=True)


def build_options(item_meta: dict, cat_inp: dict, historical_max: dict) -> tuple[list, list, dict]:
    """构造单品离散 (m,q) 选项。

    m 网格：>=11 等距点 + m_ref_i + 2B 品类 07-01 最优加成（若位于单品边界内）。
    q 集：2.5 + 各场景断点 D_is(m)/(1-loss)（>=2.5，<=M_i）+ 分位数 + M_i。
    M_i 来自需求场景上分位与历史日需求上界（非任意常数）。
    返回 (options list, meta 列表字典, 每单品唯一 q 数)。
    """
    options = []       # 每项: dict 含 item, m, q, 及场景指标
    opt_meta = []      # 每项: (item, m_idx, q_idx)
    q_counts = {}
    for it, mi in item_meta.items():
        lo, hi = mi["m_lo"], mi["m_hi"]
        m_grid = list(np.linspace(lo, hi, M_GRID_N))
        for extra in (mi["m_ref"], cat_inp[mi["cat"]]["m_star_2b"]):
            if lo < extra < hi and not any(np.isclose(g, extra, atol=1e-9) for g in m_grid):
                m_grid.append(extra)
        m_grid = sorted(m_grid)
        m_arr = np.array(m_grid)

        # 场景基准需求（m=m_ref）：单品 56 场景需求（份额波动 + 品类残差），非固定锚点
        D_ref = mi["D_ref"]
        M_i = M_upper_bound(mi, historical_max.get(it, 0.0))
        q_set = {2.5, M_i}
        q_set.update(q for q in np.quantile(D_ref / (1.0 - mi["loss"]), [0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
                     if 2.5 <= q <= M_i)
        for m in m_arr:
            D_m = D_ref * (m / mi["m_ref"]) ** mi["beta"]
            for q in (D_m / (1.0 - mi["loss"])):
                if 2.5 <= q <= M_i:
                    q_set.add(round(q, Q_ROUND))
        q_arr = np.array(sorted(q_set))
        q_counts[it] = len(q_arr)

        # 预计算每个 (m,q) 的场景指标
        factor = (m_arr[:, None] / mi["m_ref"]) ** mi["beta"]   # (n_m, 56)
        D_m = D_ref[None, :] * factor                          # (n_m, 56)
        for j, m in enumerate(m_arr):
            d_j = D_m[j]                                      # (56,)
            p = m * mi["c"]
            for q in q_arr:
                avail = q * (1.0 - mi["loss"])
                S = np.minimum(d_j, avail)
                profit = p * S - mi["c"] * q
                exp_d = float(d_j.mean())
                exp_s = float(S.mean())
                fill = exp_s / exp_d if exp_d > 1e-12 else np.nan
                options.append({
                    "item_code": it, "m": float(m), "q": float(q), "price": float(p),
                    "exp_demand": exp_d, "exp_sales": exp_s,
                    "exp_unmet": float((d_j - S).mean()),
                    "loss_qty": float(q * mi["loss"]),
                    "fill_rate": fill,
                    "supply_adequacy": float(np.mean(d_j <= avail + 1e-9)),
                    "exp_profit": float(profit.mean()),
                })
                opt_meta.append((it, m, q))
    return options, opt_meta, q_counts


def historical_max_daily(item_sales: pd.DataFrame, items: set) -> dict:
    isd = item_sales[item_sales["item_code"].isin(items) & (item_sales["sale_date"] <= WEEK_END)]
    return isd.groupby("item_code")["gross_qty"].max().to_dict()


# ----------------------------------------------------------------------------
# MILP 两阶段求解
# ----------------------------------------------------------------------------
def solve_milp(options: list, item_meta: dict, cat_inp: dict, target_c: dict,
               select_count: tuple | None = None):
    """两阶段词典序 MILP（scipy.milp / HiGHS）。

    阶段一：最大化品类最小期望满足率 rho；
    阶段二：固定 rho>=rho*-0.005 后最大化总期望利润。
    固定入选数通过 select_count=(lo, hi) 控制（缺省 27–33）。
    返回 (status, rho_star, profit, selected, gap, runtime, slacks)。
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = len(options)
    ES = np.array([o["exp_sales"] for o in options], dtype=float)
    PR = np.array([o["exp_profit"] for o in options], dtype=float)
    it_of = np.array([o["item_code"] for o in options])
    cat_of = np.array([item_meta[it]["cat"] for it in it_of])
    rho_pos = n

    cats = sorted(cat_inp.keys())

    base_constraints = []   # (Arow dict, lb, ub)
    # 1) 入选数
    base_constraints.append(({j: 1.0 for j in range(n)},
                             select_count[0] if select_count else 27.0,
                             select_count[1] if select_count else 33.0))
    # 2) 每单品至多选 1 个选项
    items = list(item_meta.keys())
    item_idx = {it: np.flatnonzero(it_of == it) for it in items}
    for it in items:
        base_constraints.append(({int(j): 1.0 for j in item_idx[it]}, 0.0, 1.0))
    # 3) 品类覆盖率：Σ ES_ik·x_ik - target_c·rho >= 0
    for c in cats:
        idx = np.flatnonzero(cat_of == c)
        row = {int(j): ES[j] for j in idx}
        row[rho_pos] = -target_c[c]
        base_constraints.append((row, 0.0, np.inf))

    def build_matrix(constraints):
        n_rows = len(constraints)
        A = np.zeros((n_rows, n + 1))
        for r, (row, lb, ub) in enumerate(constraints):
            for j, v in row.items():
                A[r, j] = v
        lb = np.array([c[1] for c in constraints])
        ub = np.array([c[2] for c in constraints])
        return A, lb, ub

    A1, lb1, ub1 = build_matrix(base_constraints)
    integrality = np.concatenate([np.ones(n, dtype=int), np.zeros(1, dtype=int)])
    bounds = Bounds(np.zeros(n + 1), np.ones(n + 1))

    def run(A, lb, ub, c_obj):
        return milp(c=c_obj, constraints=LinearConstraint(A, lb, ub),
                    integrality=integrality, bounds=bounds,
                    options={"mip_rel_gap": MIP_REL_GAP, "time_limit": MIP_TIME_LIMIT})

    # 阶段一：max rho
    c1 = np.zeros(n + 1); c1[rho_pos] = -1.0
    t0 = time.perf_counter()
    r1 = run(A1, lb1, ub1, c1)
    t1 = time.perf_counter()
    if r1.x is None:
        # 无任何可行解（含超时无 incumbent）
        return dict(status=f"stage1_no_solution({r1.message})", rho_star=None, profit=None,
                    selected=[], gap=float("nan"), runtime=t1 - t0, slacks=None, rho=0.0,
                    stage1_runtime=t1 - t0, stage2_runtime=0.0, select_count=select_count)
    rho_star = float(r1.x[rho_pos])

    # 阶段二：max profit，rho >= rho_star-0.005
    floor = max(0.0, rho_star - 0.005)
    stage2 = base_constraints + [({rho_pos: 1.0}, floor, 1.0)]
    A2, lb2, ub2 = build_matrix(stage2)
    c2 = np.zeros(n + 1); c2[:n] = -PR
    t2 = time.perf_counter()
    r2 = run(A2, lb2, ub2, c2)
    t3 = time.perf_counter()
    if r2.x is None:
        return dict(status=f"stage2_no_solution({r2.message})", rho_star=rho_star, profit=None,
                    selected=[], gap=float("nan"), runtime=t3 - t0, slacks=None, rho=rho_star,
                    stage1_runtime=t1 - t0, stage2_runtime=t3 - t2, select_count=select_count)
    x = np.round(r2.x[:n]).astype(int)
    selected = [j for j in range(n) if x[j] == 1]
    profit = float(PR[selected].sum())
    # 约束松弛（阶段二矩阵）
    act = A2 @ r2.x
    slacks = {i: {"lb": float(lb2[i] - act[i]), "ub": float(act[i] - ub2[i])}
              for i in range(len(stage2))}
    gap = float(r2.mip_gap) if r2.mip_gap is not None else float("nan")
    # status：最优 或 超时/次优但保留 incumbent（如实报告，不隐藏低质量解）
    status = "optimal" if r2.success else f"suboptimal({str(r2.message).strip()[:60]})"
    return dict(status=status, rho_star=rho_star, profit=profit, selected=selected,
                gap=gap, runtime=t3 - t0, slacks=slacks, rho=float(r2.x[rho_pos]),
                stage1_runtime=t1 - t0, stage2_runtime=t3 - t2,
                select_count=select_count)


# ----------------------------------------------------------------------------
# 汇总与敏感性
# ----------------------------------------------------------------------------
def summarize(options, selected, item_meta, cat_inp, target_c):
    sel = [options[j] for j in selected]
    df = pd.DataFrame(sel)
    total_profit = float(df["exp_profit"].sum())
    # 边界命中：m 落在单品 [m_lo, m_hi] 的端点
    bh = 0
    for _, r in df.iterrows():
        it = r["item_code"]; mi = item_meta[it]
        if np.isclose(r["m"], mi["m_lo"], atol=1e-9) or np.isclose(r["m"], mi["m_hi"], atol=1e-9):
            bh += 1
    fill_by_cat = {}
    sales_by_cat = {}
    for c in cat_inp:
        mask = df["item_code"].map(lambda it: item_meta[it]["cat"] == c)
        sales_by_cat[c] = float(df.loc[mask, "exp_sales"].sum())
        fill_by_cat[c] = sales_by_cat[c] / target_c[c] if target_c[c] > 0 else np.nan
    min_fill = min(fill_by_cat.values())
    n_sel = df["item_code"].nunique()
    return {
        "n_selected": n_sel, "total_profit": total_profit, "boundary_hits": bh,
        "min_fill": min_fill, "fill_by_cat": fill_by_cat, "sales_by_cat": sales_by_cat,
        "selected_df": df,
    }


def run_solve(inp, cat_inp, items, kappa, cost_mode, beta_map, target_c,
              select_count=None, hist_max=None, tau=TAU_DEF):
    """完整求解一次，返回汇总 + 选项 + selected 索引。固定入选数由 select_count 控制。"""
    demand_inputs, scenarios, cost_df, mref_df, item_meta = build_item_data(
        inp, cat_inp, items, kappa, cost_mode, beta_map, tau=tau)
    options, opt_meta, q_counts = build_options(item_meta, cat_inp, hist_max)
    res = solve_milp(options, item_meta, cat_inp, target_c, select_count=select_count)
    summ = summarize(options, res["selected"], item_meta, cat_inp, target_c) if res["selected"] else None
    return dict(res=res, summ=summ, options=options, item_meta=item_meta,
                demand_inputs=demand_inputs, scenarios=scenarios,
                cost_df=cost_df, mref_df=mref_df, q_counts=q_counts)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    print("[1/7] 加载数据与候选集 ...")
    inp = load_inputs()
    cat_inp = load_category_inputs(inp)
    main_set, ext_set = build_candidate_sets(inp)
    audit = build_candidate_audit(inp, main_set, ext_set)
    audit.to_csv(TABLES / "p3_candidate_audit.csv", index=False, encoding="utf-8-sig")
    print(f"      主候选（周内正销售）{len(main_set)}、扩展候选（周内有价）{len(ext_set)}；候选审计表已写。")

    print("[2/7] 构造单品需求锚点与场景（κ=5）...")
    # 主 β（λ=1000）
    beta_map = {c: v["beta"] for c, v in cat_inp.items()}
    target_c = {c: v["target"] for c, v in cat_inp.items()}
    hist_max = historical_max_daily(inp["item_sales"], main_set)
    demand_inputs, scenarios, cost_df, mref_df, item_meta = build_item_data(
        inp, cat_inp, main_set, KAPPA_DEF, "last", beta_map)
    demand_inputs.to_csv(TABLES / "p3_item_demand_inputs.csv", index=False, encoding="utf-8-sig")
    scenarios.to_csv(TABLES / "p3_item_demand_scenarios.csv", index=False, encoding="utf-8-sig")
    # P1：cost/mref 表保留唯一 item_code 主键（reset_index）
    cost_df.reset_index().to_csv(TABLES / "p3_item_cost.csv", index=False, encoding="utf-8-sig")
    mref_df.reset_index().to_csv(TABLES / "p3_item_mref_bounds.csv", index=False, encoding="utf-8-sig")
    assert cost_df.index.is_unique and len(cost_df) == len(main_set)
    assert mref_df.index.is_unique and len(mref_df) == len(main_set)
    print(f"      单品需求锚点 {len(demand_inputs)} 行；场景长表 {len(scenarios)} 行"
          f"（{N_SCEN} 场景，28 营业日份额 x2 + 品类残差，seed 置换配对）。")
    # R10：逐单品份额诊断（由场景长表 + 锚点表程序化生成并断言）
    share_diag = build_share_diagnostics(scenarios, demand_inputs)
    share_diag.to_csv(TABLES / "p3_item_share_diagnostics.csv", index=False, encoding="utf-8-sig")
    print(f"      逐单品份额诊断表 {len(share_diag)} 行；56 场景份额均值与锚点最大偏差 "
          f"{share_diag['mean_anchor_abs_diff'].max():.1e}。")

    print("[3/7] 构造 (m,q) 选项并两阶段 MILP 求解 ...")
    options, opt_meta, q_counts = build_options(item_meta, cat_inp, hist_max)
    m_audit = build_M_audit(item_meta, hist_max)
    m_audit.to_csv(TABLES / "p3_item_mi_audit.csv", index=False, encoding="utf-8-sig")
    print(f"      选项数 {len(options)}（{len(q_counts)} 单品，中位 {int(np.median(list(q_counts.values())))} q 档）")
    res = solve_milp(options, item_meta, cat_inp, target_c)
    summ = summarize(options, res["selected"], item_meta, cat_inp, target_c)
    print(f"      阶段一 rho*={res['rho_star']:.4f}；阶段二利润={summ['total_profit']:.2f} 元；"
          f"入选 {summ['n_selected']} 个；status={res['status']}；MIP gap={res['gap']:.2e}；"
          f"耗时 {res['runtime']:.1f}s")
    assert summ is not None and res["rho_star"] is not None
    assert res["status"].startswith("optimal") or res["status"].startswith("suboptimal"), res["status"]
    assert 27 <= summ["n_selected"] <= 33, summ["n_selected"]
    assert abs(res["rho"] - res["rho_star"]) <= 0.005 + 1e-6

    print("[4/7] 输出主策略表与品类覆盖 ...")
    sel_df = summ["selected_df"].copy()
    sel_df = sel_df.merge(
        pd.DataFrame([{"item_code": it, "item_name": item_meta[it]["name"],
                       "cat_code": item_meta[it]["cat"], "cat_name": inp["cat_name"][item_meta[it]["cat"]],
                       "m_ref": item_meta[it]["m_ref"], "m_lo": item_meta[it]["m_lo"],
                       "m_hi": item_meta[it]["m_hi"], "bound_source": item_meta[it]["bound_source"],
                       "cost": item_meta[it]["c"], "loss": item_meta[it]["loss"],
                       "beta": item_meta[it]["beta"]} for it in sel_df["item_code"].unique()]),
        on="item_code", how="left",
    )
    sel_df["boundary_hit"] = sel_df.apply(
        lambda r: int(np.isclose(r["m"], r["m_lo"], atol=1e-9) or np.isclose(r["m"], r["m_hi"], atol=1e-9)), axis=1)
    sel_df["boundary_side"] = sel_df.apply(
        lambda r: ("lo" if np.isclose(r["m"], r["m_lo"], atol=1e-9) else
                   "hi" if np.isclose(r["m"], r["m_hi"], atol=1e-9) else ""), axis=1)
    sel_df = sel_df.sort_values(["cat_code", "item_code"]).reset_index(drop=True)
    cols = ["item_code", "item_name", "cat_code", "cat_name", "m_star", "price_star", "cost",
            "loss", "q_star", "m_ref", "m_lo", "m_hi", "bound_source", "beta",
            "expected_demand", "expected_sales", "expected_unmet_demand", "loss_qty", "fill_rate",
            "supply_adequacy", "expected_profit", "boundary_hit", "boundary_side"]
    sel_df = sel_df.rename(columns={"m": "m_star", "price": "price_star", "q": "q_star",
                                    "exp_demand": "expected_demand", "exp_sales": "expected_sales",
                                    "exp_unmet": "expected_unmet_demand", "exp_profit": "expected_profit"})
    sel_df[cols].to_csv(TABLES / "p3_item_strategy.csv", index=False, encoding="utf-8-sig")

    cov_rows = []
    for c in sorted(cat_inp):
        mask = sel_df["cat_code"] == c
        cov_rows.append({
            "cat_code": c, "cat_name": inp["cat_name"][c],
            "target_2b_expected_demand": round(target_c[c], 4),
            "d0_anchor": round(cat_inp[c]["d0"], 4),
            "n_candidates": int((demand_inputs["cat_code"] == c).sum()),
            "n_selected": int(mask.sum()),
            "expected_demand_sum": round(float(sel_df.loc[mask, "expected_demand"].sum()), 4),
            "expected_sales_sum": round(float(sel_df.loc[mask, "expected_sales"].sum()), 4),
            "fill_rate_vs_target": round(float(sel_df.loc[mask, "expected_sales"].sum() / target_c[c]), 4),
            "unmet_demand_sum": round(float(sel_df.loc[mask, "expected_unmet_demand"].sum()), 4),
        })
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(TABLES / "p3_category_coverage.csv", index=False, encoding="utf-8-sig")

    print("[5/7] 敏感性（候选集/数量/收缩/成本/弹性）...")
    sens_rows = []
    main_selected = set(sel_df["item_code"])

    def sens_record(name, res2, summ2, overlap, items_used, tau=TAU_DEF):
        ok = summ2 is not None
        sc = res2.get("select_count")
        n_fixed = "27-33" if (sc is None or (sc[0] == 27 and sc[1] == 33)) else str(sc[0])
        row = {
            "scenario": name,
            "candidate_set": items_used,
            "n_fixed": n_fixed,
            "shrink_kappa": KAPPA_DEF,
            "cost_mode": "last",
            "elasticity": "lambda1000",
            "share_tau": tau,
            "n_selected": summ2["n_selected"] if ok else np.nan,
            "min_fill": round(summ2["min_fill"], 4) if ok else np.nan,
        }
        for c in sorted(cat_inp):
            row[f"fill_{inp['cat_name'][c]}"] = (round(summ2["fill_by_cat"][c], 4)
                                                 if ok else np.nan)
        row["total_profit"] = round(summ2["total_profit"], 2) if ok else np.nan
        row["boundary_hits"] = summ2["boundary_hits"] if ok else np.nan
        row["overlap_with_main"] = overlap if ok else np.nan
        row["solver_status"] = res2["status"]
        row["mip_gap"] = round(res2["gap"], 8)
        row["runtime_s"] = round(res2["runtime"], 2)
        return row

    def run_one(label, items, kappa, cost_mode, beta, tgt, sc=None, hm=None, tau=TAU_DEF):
        print(f"      > {label}：求解中（tau={tau}）...", flush=True)
        tA = time.perf_counter()
        rr = run_solve(inp, cat_inp, items, kappa, cost_mode, beta, tgt,
                       select_count=sc, hist_max=hm, tau=tau)
        dt = time.perf_counter() - tA
        s = rr["summ"]
        if s is None:
            print(f"        FAILED status={rr['res']['status']}（{dt:.1f}s，无可行解，按失败行记录）", flush=True)
        else:
            print(f"        rho*={rr['res']['rho_star']:.4f} 利润={s['total_profit']:.1f} 入选="
                  f"{s['n_selected']} min满足率={s['min_fill']:.3f}（{dt:.1f}s）", flush=True)
        return rr

    def overlap_n(s):
        return len(set(s["selected_df"]["item_code"]) & main_selected) if s is not None else np.nan

    # 1) 扩展候选集（周内有价证据 61，候选证据口径敏感性）
    ext_hist = historical_max_daily(inp["item_sales"], ext_set)
    er = run_one("extended_price_61", ext_set, KAPPA_DEF, "last", beta_map, target_c, hm=ext_hist)
    sens_rows.append(sens_record("extended_price_61", er["res"], er["summ"], overlap_n(er["summ"]), "extended"))
    # 2) 固定数量 27/30/33（主候选 49）
    for nf in (27, 30, 33):
        rr = run_one(f"count_{nf}", main_set, KAPPA_DEF, "last", beta_map, target_c,
                     sc=(nf, nf), hm=hist_max)
        sens_rows.append(sens_record(f"count_{nf}", rr["res"], rr["summ"], overlap_n(rr["summ"]), "main"))
    # 3) 收缩强度 low/high（主候选 49）
    for kname, kv in (("shrink_low_k2", KAPPA_LOW), ("shrink_high_k15", KAPPA_HIGH)):
        rr = run_one(kname, main_set, kv, "last", beta_map, target_c, hm=hist_max)
        rr["res"]["select_count"] = (27, 33)
        sens_rows.append(sens_record(kname, rr["res"], rr["summ"], overlap_n(rr["summ"]), "main"))
    # 4) 成本 = 周中位价（主候选 49）
    rr = run_one("cost_weekmedian", main_set, KAPPA_DEF, "median", beta_map, target_c, hm=hist_max)
    rr["res"]["select_count"] = (27, 33)
    sens_rows.append(sens_record("cost_weekmedian", rr["res"], rr["summ"], overlap_n(rr["summ"]), "main"))
    # 5) 弹性 λ=0 / β±25%（主候选 49）
    rec_all = inp["cat_sales"][inp["cat_sales"]["has_record"]].copy()
    rec_all["m"] = rec_all["avg_unit_price"] / rec_all["wholesale_wavg"]
    pool0, betas0, _ = final_pooled(rec_all, list(cat_inp.keys()), 0)
    b0 = dict(zip(list(cat_inp.keys()), betas0))
    rr = run_one("elasticity_lambda0", main_set, KAPPA_DEF, "last", b0, target_c, hm=hist_max)
    rr["res"]["select_count"] = (27, 33)
    sens_rows.append(sens_record("elasticity_lambda0", rr["res"], rr["summ"], overlap_n(rr["summ"]), "main"))
    for fname, f in (("beta_0.75x", 0.75), ("beta_1.25x", 1.25)):
        bm = {c: float(np.clip(beta_map[c] * f, ELAST_BOUNDS[0], ELAST_BOUNDS[1])) for c in beta_map}
        rr = run_one(fname, main_set, KAPPA_DEF, "last", bm, target_c, hm=hist_max)
        rr["res"]["select_count"] = (27, 33)
        sens_rows.append(sens_record(fname, rr["res"], rr["summ"], overlap_n(rr["summ"]), "main"))
    # 6) 份额平滑 tau（R9，主候选 49）
    for tname, tv in (("tau_low_0.25", TAU_LOW), ("tau_high_4.0", TAU_HIGH)):
        rr = run_one(tname, main_set, KAPPA_DEF, "last", beta_map, target_c, hm=hist_max, tau=tv)
        rr["res"]["select_count"] = (27, 33)
        sens_rows.append(sens_record(tname, rr["res"], rr["summ"], overlap_n(rr["summ"]), "main", tau=tv))
    # 主策略行（用于完整对照，49 销售证据主候选）
    sens_rows.insert(0, sens_record("main_sales_49", res, summ, len(main_selected), "main"))
    sens_df = pd.DataFrame(sens_rows)
    # 修正敏感行为主策略的 kappa/cost/elasticity 标签
    sens_df["shrink_kappa"] = sens_df["shrink_kappa"].astype(object)
    for name in ("shrink_low_k2", "shrink_high_k15"):
        sens_df.loc[sens_df["scenario"] == name, "shrink_kappa"] = "2" if "low" in name else "15"
    sens_df.loc[sens_df["scenario"] == "cost_weekmedian", "cost_mode"] = "median"
    for name in ("elasticity_lambda0", "beta_0.75x", "beta_1.25x"):
        sens_df.loc[sens_df["scenario"] == name, "elasticity"] = name.replace("elasticity_", "")
    sens_df.to_csv(TABLES / "p3_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(sens_df[["scenario", "n_selected", "min_fill", "total_profit", "boundary_hits",
                   "overlap_with_main", "solver_status", "mip_gap", "share_tau"]].to_string(index=False))

    print("[6/7] 绘图 ...")
    plt = setup_matplotlib()
    plot_selected_items(sel_df, inp, plt)
    plot_category_coverage(cov_df, inp, plt)
    plot_profit_composition(sel_df, inp, plt)
    plot_sensitivity(sens_df, inp, plt)

    print("[7/7] 关键结论 ...")
    write_findings(inp, cat_inp, main_set, ext_set, audit, demand_inputs, scenarios,
                   sel_df, cov_df, sens_df, res, summ, q_counts, beta_map, target_c, t0, m_audit,
                   share_diag)

    print("\n--- 主策略摘要 ---")
    for c in sorted(cat_inp):
        g = sel_df[sel_df["cat_code"] == c]
        fb = cov_df.loc[cov_df["cat_code"] == c, "fill_rate_vs_target"].iloc[0]
        print(f"  {inp['cat_name'][c]}：入选 {len(g)} 个单品，满足率 {fb:.3f}，利润 {g['expected_profit'].sum():.1f} 元")
    print(f"入选总数 {summ['n_selected']}；总期望利润 {summ['total_profit']:.2f} 元；"
          f"min 品类满足率 {summ['min_fill']:.4f}；价格边界命中 {summ['boundary_hits']}/{summ['n_selected']}")
    print(f"主策略 status={res['status']}，MIP gap={res['gap']:.2e}。")
    print(f"\n完成。总耗时 {time.perf_counter() - t0:.1f}s。")
    print("PROBLEM3_RUN_COMPLETED")


# ----------------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------------
def plot_selected_items(sel_df, inp, plt):
    fig, ax = plt.subplots(figsize=(13, 6.5))
    cats = sorted(sel_df["cat_code"].unique())
    palette = [plt.cm.tab10(i) for i in range(10)]
    pos = 0
    ticks, labels = [], []
    cat_mid = {}
    for c in cats:
        g = sel_df[sel_df["cat_code"] == c].sort_values("q_star", ascending=False)
        start = pos
        for _, r in g.iterrows():
            ax.bar(pos, r["q_star"], color=palette[cats.index(c) % 10], width=0.8, alpha=0.8)
            ax.text(pos, r["q_star"], f"{r['q_star']:.0f}", ha="center", va="bottom", fontsize=7)
            ticks.append(pos); labels.append(f"{r['item_name'][:6]}\n{r['price_star']:.1f}元")
            pos += 1
        ax.axvline(pos - 0.5, color="gray", lw=0.5)
        cat_mid[c] = (start + pos - 1) / 2
    ylim = ax.get_ylim()
    ax.set_ylim(ylim[0], ylim[1] * 1.10)
    for c in cats:
        ax.text(cat_mid[c], ylim[1] * 1.06, inp["cat_name"][c], ha="center", fontsize=10, color="black")
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("补货量 (kg)"); ax.set_title("问题 3：入选单品补货量（标注为售价 元/kg）")
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_selected_items.png", dpi=150)
    plt.close(fig)


def plot_category_coverage(cov_df, inp, plt):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    cats = cov_df["cat_code"].tolist()
    x = np.arange(len(cats)); w = 0.35
    ax.bar(x - w / 2, cov_df["target_2b_expected_demand"], w, label="目标 (2B 07-01 期望需求)", alpha=0.7)
    ax.bar(x + w / 2, cov_df["expected_sales_sum"], w, label="入选单品期望销量", alpha=0.85)
    ax2 = ax.twinx()
    ax2.plot(x, cov_df["fill_rate_vs_target"], "o-", color="tab:red", label="满足率 vs 目标")
    ax.set_xticks(x); ax.set_xticklabels([inp["cat_name"][c] for c in cats], fontsize=9)
    ax.set_ylabel("kg"); ax2.set_ylabel("满足率"); ax.set_title("问题 3：六品类需求满足")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_category_coverage.png", dpi=150)
    plt.close(fig)


def plot_profit_composition(sel_df, inp, plt):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    # 品类利润构成
    cats = sorted(sel_df["cat_code"].unique())
    prof_by_cat = sel_df.groupby("cat_code")["expected_profit"].sum()
    axes[0].bar(range(len(cats)), [prof_by_cat.get(c, 0) for c in cats], color="tab:blue", alpha=0.8)
    axes[0].set_xticks(range(len(cats))); axes[0].set_xticklabels([inp["cat_name"][c] for c in cats], rotation=20, fontsize=8)
    axes[0].set_ylabel("期望利润 (元)"); axes[0].set_title("品类利润构成")
    # 单品利润散点（按利润排序，低利润强制入选项在左）
    g = sel_df.sort_values("expected_profit")
    axes[1].bar(range(len(g)), g["expected_profit"], color="tab:green", alpha=0.75)
    axes[1].set_xticks(range(len(g))); axes[1].set_xticklabels([r["item_name"][:6] for _, r in g.iterrows()], rotation=90, fontsize=6)
    axes[1].set_ylabel("期望利润 (元)"); axes[1].set_title("单品利润构成（低利润项常为满足率强入）")
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_profit_composition.png", dpi=150)
    plt.close(fig)


def plot_sensitivity(sens_df, inp, plt):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    groups = {
        "候选集": sens_df[sens_df["scenario"].isin(["main_sales_49", "extended_price_61"])],
        "固定数量": sens_df[sens_df["scenario"].str.startswith("count_")],
        "收缩强度": sens_df[sens_df["scenario"].str.startswith("shrink_")],
        "成本口径": sens_df[sens_df["scenario"].isin(["main_sales_49", "cost_weekmedian"])],
        "弹性": sens_df[sens_df["scenario"].isin(["main_sales_49", "elasticity_lambda0", "beta_0.75x", "beta_1.25x"])],
    }
    for ax, (name, sub) in zip(axes, groups.items()):
        ax.bar(sub["scenario"], sub["total_profit"], color="tab:blue", alpha=0.75)
        for xi, (p, n) in enumerate(zip(sub["total_profit"], sub["n_selected"])):
            ax.annotate(f"{p:.0f}\n({n}项)", (xi, p), textcoords="offset points", xytext=(0, 3), fontsize=7, ha="center")
        ax.set_title(name, fontsize=11); ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.set_ylabel("总期望利润 (元)")
    axes[-1].axis("off")
    axes[-1].text(0.05, 0.5, "各敏感性场景总期望利润（标注为入选单品数）。\n主策略 main_sales_49 为参照。",
                  fontsize=11, va="center")
    fig.suptitle("问题 3 敏感性：候选集/数量/收缩/成本/弹性", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES / "p3_sensitivity.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 关键结论
# ----------------------------------------------------------------------------
def write_findings(inp, cat_inp, main_set, ext_set, audit, demand_inputs, scenarios,
                   sel_df, cov_df, sens_df, res, summ, q_counts, beta_map, target_c, t0, m_audit,
                   share_diag=None, total_seconds: float | None = None):
    L = []
    L.append("# 问题 3 关键结论（p3_key_findings）\n")
    L.append("说明：在 2023-06-24..06-30 可售单品中为 2023-07-01 选择 27–33 个并给出"
             "逐单品补货量与售价，尽量满足六品类需求并最大化期望利润。仅用 2023-06-30 及以前信息；seed=42。\n")
    L.append("## 候选集（`p3_candidate_audit.csv`）\n")
    L.append(f"- 主候选（周内正销售证据，题面「可售品种」）**{len(main_set)}**；扩展候选（周内有价证据）**{len(ext_set)}**；主 ⊆ 扩展。")
    L.append("- 均由附件 1/2/3 重新生成并断言数量；不按利润或未来销量事后筛选。批发价记录本身不足以证明可订/可售"
             "（问题 4 已冻结判断），因此主方案以销售记录为准，有价集仅作候选证据口径敏感性。\n")
    L.append("## 需求锚点与场景（`p3_item_demand_inputs.csv`、`p3_item_demand_scenarios.csv`）\n")
    L.append("- 原始得分 = 平均(近7日份额、近28日份额、历史同星期份额)，稀疏品向品类长期份额收缩；"
             "收缩权重 λ=n_eff/(n_eff+κ)，κ=5。归一后 D_i0=w_norm·D0_c，断言 Σ=D0_c。")
    L.append("- **R9 份额结构**：取预测日（07-01）前最近 28 个实际营业日的品类内单品毛销量份额，"
             "零销量/稀疏品按 w(i,d)=[sales(i,d)+tau·anchor(i)]/[cat_sales(d)+tau] 平滑，tau=1.0 kg（固定，敏感性见下）。"
             "28 个日份额向量各用两次、以 seed=42 确定性置换与 2B 的 56 个品类有符号残差配对（不取绝对值/不改方向），"
             "输出 share_source_date。")
    L.append("- 对每品类 56×单品份额做 IPF/raking：每场景份额和=1、单品 56 场景平均份额=norm_share 锚点"
             f"（最大偏差 ≤1e-6，已断言）；item_demand_ref(i,s)=item_share(i,s)·max(0, D0_c+e_cs)。")
    L.append("- 场景表每品类**份额向量随场景变化**（非常数复制）；"
             "各品类唯一份额向量数 " + "、".join(
                 f"{inp['cat_name'][c]}={n}" for c, n in _scenario_unique_counts(scenarios, inp).items()) + "。")
    L.append("- 来源日期：28 个营业日（2023-05-24..2023-06-30 内最后 28 个实际营业日），每个日期在 56 场景中恰用 2 次。")
    L.append(f"- 近 28 营业日 0 销量单品 {int((demand_inputs['n_eff_days']==0).sum())} 个，"
             f"收缩后仍保留 prior 份额（非零需求）。")
    if share_diag is not None:
        dmax = share_diag["mean_anchor_abs_diff"].max()
        n_rt = int((share_diag["share_mean"] > share_diag["share_p95"]).sum())
        L.append(f"- **逐单品份额诊断（`p3_item_share_diagnostics.csv`，入口）**：{len(share_diag)} 个主候选单品各报告"
                 f" 56 场景份额的均值/标准差/最小值/P05/P50/P95/最大值、唯一份额值数与锚点偏差。"
                 f"56 场景份额均值与 norm_share 锚点最大绝对偏差 {dmax:.1e} ≤1e-6；{len(share_diag)} 个单品份额标准差全部 >0"
                 f"（中位 {share_diag['share_std'].median():.4f}，范围 {share_diag['share_std'].min():.4f}–"
                 f"{share_diag['share_std'].max():.4f}），份额在场景间均发生波动；每单品 56 场景含 "
                 f"{share_diag['n_unique_share'].min()}–{share_diag['n_unique_share'].max()} 个唯一份额值。")
        if n_rt:
            rt = right_tail_share_items(scenarios, share_diag)
            rt_txt = "；".join(
                f"{r['item_code']}（{r['n_scenarios_above_p95']} 个场景，来源日期 {r['source_dates']}）"
                for _, r in rt.iterrows())
            L.append(f"  - 稀疏右尾诊断（合法右偏，非失败）：**{n_rt} 个单品** share_mean > share_p95——"
                     f"均值受极端值幅度影响而 P95 按排序位置定义，属稀疏强右偏的正常现象，已保留真实极端场景"
                     f"（未截尾/温莎化/删除），不作为验证失败。单品与高份额场景来源日期：{rt_txt}。")
        L.append("")
    L.append("## 成本 / 参考加成 / 价格边界（含 M_i 审计 `p3_item_mi_audit.csv`）\n")
    L.append("- 07-01 单品成本 = 2023-06-24..06-30 最近可得批发价（主策略），周中位价用于敏感性；不读 07-01 真实批发价。")
    L.append("- m_ref_i = 近期中位加成向品类 m_ref 收缩；单品 q10/q90（≥30 加成日）或品类边界（bound_source 标记）。")
    L.append(f"- 价格响应 D_is(m)=D_is_ref·(m/m_ref_i)^β_c，β 用 λ=1000 受约束弹性（观察性近似，非单品因果弹性）。")
    L.append("- 每单品补货上界 M_i=max(场景需求 q95/(1-loss), 历史最大日 gross/(1-loss), 2.5)，"
             "来源逐单品写入 `p3_item_mi_audit.csv`（无任意常数）。\n")
    L.append("## 主策略（`p3_item_strategy.csv`、`p3_category_coverage.csv`）\n")
    L.append(f"- 入选 **{summ['n_selected']}** 个单品；总期望利润 **{summ['total_profit']:.2f} 元**；"
             f"min 品类满足率 **{summ['min_fill']:.4f}**；价格边界命中 {summ['boundary_hits']}/{summ['n_selected']}。")
    L.append(f"- 求解：status={res['status']}，阶段一 rho*={res['rho_star']:.4f}，MIP gap={res['gap']:.2e}，"
             f"总耗时 {res['runtime']:.1f}s。")
    L.append("| 品类 | 目标(期望需求) | D0锚点 | 入选 | 期望销量 | 满足率 | 期望利润(元) |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in cov_df.iterrows():
        L.append(f"| {inp['cat_name'][r['cat_code']]} | {r['target_2b_expected_demand']:.1f} | {r['d0_anchor']:.1f} | "
                 f"{int(r['n_selected'])} | {r['expected_sales_sum']:.1f} | {r['fill_rate_vs_target']:.3f} | "
                 f"{float(sel_df.loc[sel_df['cat_code']==r['cat_code'],'expected_profit'].sum()):.1f} |")
    # 价格策略与强制入选项（P3：准确的两阶段表述）
    n_lo = int((np.isclose(sel_df['m_star'], sel_df['m_lo'])).sum())
    n_hi = int((np.isclose(sel_df['m_star'], sel_df['m_hi'])).sum())
    L.append(f"- 两阶段口径：阶段一最大化最小品类期望满足率得 rho*={res['rho_star']:.4f}（可达的覆盖上界）；"
             f"阶段二固定 rho≥rho*−0.005={max(0.0, res['rho_star']-0.005):.4f} 后最大化期望利润，"
             f"最终各品类满足率≈{res['rho']:.4f}（min {summ['min_fill']:.4f}），并非强制 100%。")
    L.append(f"- 价格策略：上述阶段二解中 **{n_lo}/{len(sel_df)} 个价格贴历史下界 m_lo、{n_hi} 个贴上界 m_hi**，"
             "与问题 2B 利润优先时 42/42 贴上界 q90 相反——先满足率后利润的词典序目标压低售价以抬升需求"
             "够到品类填充率。")
    neg = sel_df['expected_profit'] < 0
    neg_cat = sel_df.loc[neg].groupby('cat_code')['expected_profit'].sum()
    neg_cat_txt = "、".join(f"{inp['cat_name'][c]}({v:.1f})" for c, v in neg_cat.items())
    L.append(f"- 强制入选项：为达 min 品类满足率≈{res['rho']:.4f}，**{int(neg.sum())}/{len(sel_df)} 个单品期望利润为负**"
             f"（合计 {float(sel_df.loc[neg,'expected_profit'].sum()):.1f} 元；品类分布 {neg_cat_txt}），"
             "系高成本、高损耗在强补满要求下为保证覆盖而强制选入。\n")
    L.append("## 敏感性（`p3_sensitivity.csv`，含 tau 维度）\n")
    L.append("| 场景 | 候选集 | 数量 | 收缩κ | 平滑τ | 成本 | 弹性 | 入选 | min满足率 | 总利润(元) | 边界命中 | 与主重合 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    def fmt(x, spec):
        if pd.isna(x):
            return "NaN"
        return str(int(x)) if spec == "d" else format(x, spec)
    for _, r in sens_df.iterrows():
        L.append(f"| {r['scenario']} | {r['candidate_set']} | {r['n_fixed']} | {r['shrink_kappa']} | "
                 f"{r['share_tau']:.2f} | {r['cost_mode']} | {r['elasticity']} | "
                 f"{fmt(r['n_selected'], 'd')} | {fmt(r['min_fill'], '.3f')} | "
                 f"{fmt(r['total_profit'], '.0f')} | {fmt(r['boundary_hits'], 'd')} | "
                 f"{fmt(r['overlap_with_main'], 'd')} |")
    _fail_sens = sens_df.loc[sens_df['n_selected'].isna(), 'scenario'].tolist()
    _feas_txt = f"，失败行（阶段二无可行解）：{'、'.join(_fail_sens)}" if _fail_sens else ""
    L.append(f"- 扩展候选集（有价证据）、固定数量、收缩强度、平滑 τ、成本口径、弹性 ±25% 均保持 27–33 入选与可行"
             f"（{len(sens_df)-len(_fail_sens)}/{len(sens_df)} 场景求解成功{_feas_txt}）；满足率与利润随约束变化，"
             "但边界解与强入现象稳健。")
    def _sens_val(scenario: str, col: str):
        return sens_df.loc[sens_df["scenario"] == scenario, col].iloc[0]
    ext_profit = float(_sens_val("extended_price_61", "total_profit"))
    ext_overlap = int(_sens_val("extended_price_61", "overlap_with_main"))
    L.append(f"- **候选集定义与需求分配的联合敏感性**：主结果（49 销售证据）**{summ['total_profit']:.2f} 元**、"
             f"扩展结果（61 有价证据）**{ext_profit:.2f} 元**均为给定候选集与品类内需求分配下的事实陈述"
             f"（两集选品重合 {ext_overlap}/{summ['n_selected']}）。扩展集比主集多 **12** 个单品，定义是最近一周"
             f"（06-24..06-30）有批发价证据但无销售记录；其中 **9 个**在最近 28 个营业日零销量，另 **3 个**在最近 28 日"
             f"有销量、但不在本周销售。比较两集会同时改变候选范围与品类内需求份额的重新归一，因此利润差"
             f"（{summ['total_profit']:.0f} vs {ext_profit:.0f} 元）是“候选定义 + 需求分配变化”的联合敏感性，"
             f"不能解释为单纯增减可选项导致利润变化；本模型不据此作超出证据的因果断言。")
    c27 = float(_sens_val("count_27", "total_profit"))
    c30 = float(_sens_val("count_30", "total_profit"))
    f27 = float(_sens_val("count_27", "min_fill"))
    f30 = float(_sens_val("count_30", "min_fill"))
    c125 = float(_sens_val("beta_1.25x", "total_profit"))
    L.append(f"- **覆盖保证代价高**：在品类内份额带真实跨日波动的 56 场景下，要求每品类期望满足率不低于 "
             f"rho*−0.005={max(0.0, res['rho_star']-0.005):.4f}（约 99.4% 的高覆盖水平）使主策略"
             f"总期望利润为 **负**（{summ['total_profit']:.1f} 元）。原因：单品份额不确定时须加大订购量 q 以覆盖"
             f"高份额场景（可售量 q(1−loss) 抬高、日末无残值），同时压低售价以抬需求够到填充率——先满足率后利润的"
             f"目标在不确定性下代价显著。保持高覆盖而收紧可选单品数（count_27/30，min 满足率 {f27*100:.1f}%/"
             f"{f30*100:.1f}%）利润为 {c27:.1f}/{c30:.1f} 元，说明覆盖约束与可选单品数共同决定负利润水平；更高弹性"
             f"的需求响应（beta_1.25x）使利润改善到 {c125:.1f} 元。")
    L.append(f"- 平滑 τ 敏感性：τ={TAU_LOW}（保留更多日波动）与 τ={TAU_HIGH}（更强收缩向锚点）均在可行域内求解；"
             f"利润随 τ 变化见上表（tau_low_0.25 / tau_high_4.0），份额结构波动显著性与锚点一致性不受 τ 影响"
             "（raking 后均值恒=锚点）。")
    n_opt = int((sens_df['solver_status'] == 'optimal').sum())
    n_sub = int(sens_df['solver_status'].str.startswith('suboptimal').sum())
    sub_names = "、".join(sens_df.loc[sens_df['solver_status'].str.startswith('suboptimal'), 'scenario'].tolist())
    n_fail = int(sens_df['solver_status'].str.startswith('stage').sum())
    fail_names = "、".join(sens_df.loc[sens_df['solver_status'].str.startswith('stage'), 'scenario'].tolist())
    extra = f"；{n_fail} 个场景（{fail_names}）阶段二超时无可行解，如实记录为失败行" if n_fail else ""
    if n_sub == 0 and n_fail == 0:
        L.append(f"- 求解质量：{n_opt}/{len(sens_df)} 场景 status=optimal（gap≈1e-3），无失败/次优行。\n")
    else:
        L.append(f"- 求解质量：{n_opt}/{len(sens_df)} 场景 status=optimal（gap≈1e-3）；"
                 f"{n_sub} 个场景（{sub_names}）300s 时限内未收敛，如实记录 incumbent 与 gap，其利润为可行解下界"
                 f"{extra}。\n")
    L.append("## 限制与口径\n")
    L.append("- 需求锚点只分配到候选单品，非候选单品需求视为由候选吸收（选品即供货范围）。")
    L.append("- 利润口径 avail=q(1-loss)、sales=min(D,avail)、profit=p·sales−c·q；日末无残值，无双扣减。")
    L.append("- 单品弹性用品类受约束弹性为观察性近似；q 断点按 56 场景需求构造并经历史/上分位 M_i 上限约束。")
    L.append("- 份额平滑 tau 为固定伪计数（kg），其取值的敏感性已随表报告；raking 保证 56 场景平均份额=锚点，"
             "不引入随机噪声。")
    _total = total_seconds if total_seconds is not None else (time.perf_counter() - t0)
    L.append(f"\n运行总耗时 {_total:.1f}s。")
    L.append("")
    (TABLES / "p3_key_findings.md").write_text("\n".join(L), encoding="utf-8")


def _scenario_unique_counts(scenarios: pd.DataFrame, inp: dict) -> dict:
    """每品类 56 场景中唯一份额向量数（按场景内单品份额元组去重）。"""
    out = {}
    g = scenarios.groupby(["category", "scenario_id"])["item_share"]
    uniq = {}
    for (c, _s), vals in g:
        # 同一品类场景内单品按 item 顺序固定（scenarios 按 item_code 排序），字节元组即可比
        uniq.setdefault(c, set()).add(vals.round(8).to_numpy().tobytes())
    for c in sorted(uniq):
        out[c] = len(uniq[c])
    return out


if __name__ == "__main__":
    main()
