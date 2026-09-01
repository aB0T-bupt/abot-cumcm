# -*- coding: utf-8 -*-
"""
问题 2B：品类级补货与定价联合优化
=================================

从项目根目录运行：

    python src/problem2_optimize.py

使用已冻结的问题 2A 产物：
- p2_demand_forecast.csv / p2_cost_forecast.csv：未来 7 日点预测与经验区间
- p2_constrained_elasticity.csv：lambda=1000 受约束部分池化弹性 beta_c
- p2_markup_bounds.csv：历史加成分位数（q05/q10/q90/q95）与 m_ref（最近 28 记录日中位）
- p2_elasticity_pooling_cv.csv：lambda 时间块验证（敏感性说明用）
- p2_demand_cv_metrics.csv：滚动冠军与合并 RMSE（重建一致性断言）
- data/processed/daily_category_sales.csv：重建滚动残差
- 23-c/附件4.xlsx：6 个品类平均损耗率（百分比，见 eda_baseline.read_attachment4）

核心模型（与 CURRENT_TASK.md 公式一致）：
    D0_ct      = 需求点预测，解释为 m_ref_c 基准定价下的需求锚点（非无条件因果需求）
    c_ct       = 成本点预测
    m_ref_c    = 最近 28 个记录日中位加成
    p_ct       = m_ct * c_ct
    D_cts(m)   = max(0, D0_ct + e_cs) * (m_ct / m_ref_c)^beta_c , e_cs 为有符号滚动残差
    A_ct       = q_ct * (1 - loss_c)
    S_cts      = min(D_cts, A_ct)
    profit_cts = p_ct * S_cts - c_ct * q_ct
    主目标：max mean_s(profit_cts)，q>=0；日末未售无残值（保守假设）。

求解：m 主网格 >=401 等距点（含 q10/q90，m_ref 若在界内则插入）；给定 m 时 q 候选取 0
及各场景 D_s/(1-loss) 断点（分段线性目标在断点处取全局最优）；801 点收敛复核，总利润
变化 >0.1% 则继续加密。基线策略 m=m_ref、q=D0/(1-loss)，使用完全相同的场景与成本口径。

固定 seed=42；不得读取 2023-07-01 之后信息；不改写问题 2A 已冻结结论；不开始问题 3。
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from eda_baseline import read_attachment4  # noqa: E402
from problem2_forecast import (  # noqa: E402
    HORIZON,
    ORIGINS,
    SALE_START,
    build_category_panels,
    fill_past_only,
    final_pooled,
    forecast_one,
    load_inputs,
)

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SEED = 42
np.random.seed(SEED)

DEMAND_MODELS = ["seasonal_naive_7", "ets", "hgboost"]  # 与 2A 一致（冠军重建用）
FORECAST_DATES = [f"2023-07-{d:02d}" for d in range(1, 8)]

N_GRID_BASE = 401
N_GRID_FINE = 801
CONV_TOL = 0.001  # 总利润相对变化 <=0.1% 视为收敛
ELAST_BOUNDS = (-3.0, -0.05)


def cjk_font_ready() -> bool:
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    return any(f in names for f in ("Microsoft YaHei", "SimHei", "DengXian"))


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if cjk_font_ready():
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian"]
        plt.rcParams["axes.unicode_minus"] = False
    return plt


# ----------------------------------------------------------------------------
# B. 重建滚动验证有符号残差（与 2A 完全相同切分与冠军）
# ----------------------------------------------------------------------------
def build_signed_cv_residuals(panels, model_map):
    """按 2A 完全相同的 8 个滚动原点、每折 7 天递归，用冠军模型重建逐日预测，
    仅保留 has_record=True 的验证日，保存有符号残差 e=actual-prediction。"""
    rows = []
    for code, p in panels.items():
        model = model_map[code]
        s, rec = p["gross"], p["record"]
        for fold, origin in enumerate(ORIGINS, start=1):
            train_slice = s.loc[:origin]
            filled = fill_past_only(train_slice)
            train_rec = rec.loc[:origin].to_numpy(dtype=bool)
            pred, status = forecast_one(model, filled, train_rec, SALE_START, strict=True)
            if status["fit_status"] != "ok":
                raise RuntimeError(f"{code}/{model} 滚动重建拟合失败：{status['error_type']}")
            val_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON)
            actual = s.loc[val_dates].to_numpy(dtype=float)
            valid = np.isfinite(actual)
            for h, (d, a, pr) in enumerate(zip(val_dates, actual, pred), start=1):
                if not valid[h - 1]:
                    continue
                rows.append({
                    "cat_code": code, "cat_name": p["name"], "fold": fold,
                    "origin_date": origin.date(), "horizon_day": h,
                    "date": d.date(), "model": model,
                    "actual": float(a), "prediction": float(pr),
                    "signed_residual": float(a - pr),
                })
    return pd.DataFrame(rows)


def verify_cv_consistency(cv_pred, dm_metrics, model_map):
    """断言：冠军模型逐品类一致，且按 2A 口径重建的合并 RMSE 与 p2_demand_cv_metrics
    一致（误差 < 1e-6），每品类恰 56 个残差。"""
    for code, model in model_map.items():
        ch_csv = dm_metrics.loc[
            (dm_metrics["cat_code"] == code) & (dm_metrics["is_champion"] == 1), "model"
        ].iloc[0]
        assert ch_csv == model, f"{code} 冠军不一致：CSV={ch_csv} 重建={model}"
        sub = cv_pred[cv_pred["cat_code"] == code]
        assert len(sub) == 56, f"{code} 残差数 {len(sub)} != 56"
        rmse = float(np.sqrt(np.mean(sub["signed_residual"] ** 2)))
        expected = float(dm_metrics.loc[
            (dm_metrics["cat_code"] == code) & (dm_metrics["is_champion"] == 1),
            "merged_rmse",
        ].iloc[0])
        assert abs(rmse - expected) < 1e-6, f"{code} 重建 RMSE {rmse:.6f} != CSV {expected:.6f}"
    return True


# ----------------------------------------------------------------------------
# 需求场景与利润
# ----------------------------------------------------------------------------
def demand_arr(D0: float, resid: np.ndarray, m: float, m_ref: float, beta: float) -> np.ndarray:
    """D_s(m) = max(0, D0 + e_s) * (m/m_ref)^beta，返回 56 个等概率场景需求。"""
    base = np.maximum(0.0, D0 + resid)
    return base * (m / m_ref) ** beta


def best_q_for_D(D_s: np.ndarray, m: float, c: float, loss: float):
    """给定需求场景 D_s，枚举 q 候选 {0} ∪ {D_s/(1-loss)}（分段线性目标断点），
    返回 (q*, 期望利润, S_s, D_s, A)。场景级恒有 S<=D 且 S<=A=q*(1-loss)。"""
    q_cands = np.concatenate([[0.0], D_s / (1.0 - loss)])
    q_cands = np.maximum(q_cands, 0.0)
    q_cands = np.unique(np.round(q_cands, 10))
    A = q_cands * (1.0 - loss)
    S = np.minimum(D_s[None, :], A[:, None])
    profit = m * c * S - c * q_cands[:, None]
    prof = profit.mean(axis=1)
    j = int(np.argmax(prof))
    return q_cands[j], float(prof[j]), S[j], D_s, float(A[j])


def build_grid(lo, hi, n_grid, m_ref):
    grid = np.linspace(lo, hi, n_grid)
    if lo < m_ref < hi and not np.any(np.isclose(grid, m_ref, atol=1e-9)):
        grid = np.sort(np.concatenate([grid, [m_ref]]))
    return grid


def optimize_category(cd, lo, hi, n_grid, demand_k, c_arr, loss_k, beta):
    """对单个品类做 7 日联合优化。返回 (grid, curve, cells)。
    curve[i] = 7 日期望利润和（该 m 下各日取最优 q）；cells 为逐日最优结果与指标。"""
    m_ref = cd["m_ref"]
    loss = float(np.clip(cd["loss"] * loss_k, 0.0, 0.5))
    resid = cd["resid"]
    n_days = len(cd["D0"])
    grid = build_grid(lo, hi, n_grid, m_ref)
    best = [None] * n_days
    curve = np.empty(len(grid))
    for i, m in enumerate(grid):
        day_sum = 0.0
        for d in range(n_days):
            D_s = demand_arr(cd["D0"][d] * demand_k, resid, m, m_ref, beta)
            q, prof, S, Ds, A = best_q_for_D(D_s, m, c_arr[d], loss)
            day_sum += prof
            if best[d] is None or prof > best[d]["profit"]:
                best[d] = {"m": m, "q": q, "profit": prof, "D_s": Ds, "S_s": S, "A": A}
        curve[i] = day_sum
    step = (hi - lo) / (n_grid - 1)
    cells = []
    for d in range(n_days):
        b = best[d]
        m, q, prof = b["m"], b["q"], b["profit"]
        Ds, S, A = b["D_s"], b["S_s"], b["A"]
        assert np.all(S <= Ds + 1e-9) and np.all(S <= A + 1e-9), f"{cd['code']} 销售>需求或可售量"
        exp_demand = float(Ds.mean())
        exp_sales = float(S.mean())
        exp_unmet = float((Ds - S).mean())
        exp_unsold = A - exp_sales
        fill = exp_sales / exp_demand if exp_demand > 1e-12 else np.nan
        sup = float(np.mean(Ds <= A + 1e-9))
        at_lo = bool(np.isclose(m, lo, atol=step))
        at_hi = bool(np.isclose(m, hi, atol=step))
        side = ""
        if at_lo:
            side = "q10" if abs(lo - cd["q10"]) < 1e-9 else "q05"
        if at_hi:
            side = "q90" if abs(hi - cd["q90"]) < 1e-9 else "q95"
        cells.append({
            "m_star": float(m), "q_star": float(q), "price": float(m * c_arr[d]),
            "cost": float(c_arr[d]), "loss": loss, "m_ref": m_ref, "beta": beta,
            "expected_demand": exp_demand, "expected_sales": exp_sales,
            "expected_unmet_demand": exp_unmet, "expected_unsold_sellable": exp_unsold,
            "loss_qty": float(q * loss), "fill_rate": fill,
            "supply_adequacy_prob": sup, "expected_profit": prof,
            "boundary_hit": int(at_lo or at_hi), "boundary_side": side,
        })
    return grid, curve, cells


# ----------------------------------------------------------------------------
# 全品类求解与基线
# ----------------------------------------------------------------------------
def solve_all(cats, codes, names, dates, n_grid,
              demand_k=1.0, c_mode="point", loss_k=1.0, beta_map=None, bounds_mode="main"):
    rows = []
    curves = {}
    for code in codes:
        cd = cats[code]
        lo, hi = (cd["q10"], cd["q90"]) if bounds_mode == "main" else (cd["q05"], cd["q95"])
        if c_mode == "point":
            c_arr = cd["c_point"]
        elif c_mode == "lo80":
            c_arr = cd["c_lo80"]
        elif c_mode == "hi80":
            c_arr = cd["c_hi80"]
        else:
            raise ValueError(c_mode)
        beta = beta_map[code] if beta_map is not None else cd["beta"]
        grid, curve, cells = optimize_category(cd, lo, hi, n_grid, demand_k, c_arr, loss_k, beta)
        curves[code] = (grid, curve)
        for d, dt in enumerate(dates):
            rows.append({
                "cat_code": code, "cat_name": names[code], "date": dt,
                "D0": round(float(cd["D0"][d]), 4),
                "cost": round(cells[d]["cost"], 4),
                "loss": round(cells[d]["loss"], 4),
                "m_ref": round(cells[d]["m_ref"], 4),
                "beta": round(cells[d]["beta"], 4),
                "m_lo": round(float(lo), 4), "m_hi": round(float(hi), 4),
                "m_star": round(cells[d]["m_star"], 4),
                "q_star": round(cells[d]["q_star"], 4),
                "price": round(cells[d]["price"], 4),
                "expected_demand": round(cells[d]["expected_demand"], 4),
                "expected_sales": round(cells[d]["expected_sales"], 4),
                "expected_unmet_demand": round(cells[d]["expected_unmet_demand"], 4),
                "expected_unsold_sellable": round(cells[d]["expected_unsold_sellable"], 4),
                "loss_qty": round(cells[d]["loss_qty"], 4),
                "fill_rate": round(cells[d]["fill_rate"], 6) if np.isfinite(cells[d]["fill_rate"]) else np.nan,
                "supply_adequacy_prob": round(cells[d]["supply_adequacy_prob"], 6),
                "expected_profit": round(cells[d]["expected_profit"], 4),
                "boundary_hit": cells[d]["boundary_hit"],
                "boundary_side": cells[d]["boundary_side"],
            })
    df = pd.DataFrame(rows)
    total_profit = float(df["expected_profit"].sum())
    boundary_hits = int((df["boundary_hit"] == 1).sum())
    avg_fill = float(df["fill_rate"].mean())
    return df, curves, {"total_profit": total_profit, "boundary_hits": boundary_hits,
                        "avg_fill_rate": avg_fill}


def baseline_profit(cats, codes, c_mode="point", demand_k=1.0, loss_k=1.0):
    """基线：m=m_ref、q=D0/(1-loss)，同一组 56 个场景。

    为满足「优化与基线使用完全相同场景与成本口径」，基线可随敏感性场景重算：
    c_mode 切换成本三档，demand_k 缩放需求锚点，loss_k 缩放损耗率。
    β 不影响基线（在 m=m_ref 处 (m/m_ref)^β ≡ 1）。返回 (总利润, 平均填充率, DataFrame)。"""
    c_mode_map = {"point": "c_point", "lo80": "c_lo80", "hi80": "c_hi80"}
    rows = []
    for code in codes:
        cd = cats[code]
        m_ref, beta = cd["m_ref"], cd["beta"]
        loss = float(np.clip(cd["loss"] * loss_k, 0.0, 0.5))
        c_arr = cd[c_mode_map[c_mode]]
        for d, dt in enumerate(FORECAST_DATES):
            D0 = cd["D0"][d] * demand_k
            c = c_arr[d]
            q = D0 / (1.0 - loss)
            D_s = demand_arr(D0, cd["resid"], m_ref, m_ref, beta)
            S = np.minimum(D_s, q * (1.0 - loss))
            prof = float((m_ref * c * S - c * q).mean())
            exp_d = float(D_s.mean())
            exp_s = float(S.mean())
            fill = exp_s / exp_d if exp_d > 1e-12 else np.nan
            rows.append({
                "cat_code": code, "date": dt,
                "m_baseline": round(m_ref, 4), "q_baseline": round(q, 4),
                "price_baseline": round(m_ref * c, 4),
                "baseline_fill_rate": round(fill, 6) if np.isfinite(fill) else np.nan,
                "baseline_profit": round(prof, 4),
            })
    df = pd.DataFrame(rows)
    return float(df["baseline_profit"].sum()), float(df["baseline_fill_rate"].mean()), df


# ----------------------------------------------------------------------------
# 弹性场景（重算 lambda 受约束弹性）
# ----------------------------------------------------------------------------
def elasticity_scenarios(rec_all, codes, lam):
    pool, betas, slopes = final_pooled(rec_all, codes, lam)
    return pool, dict(zip(codes, betas))


def scaled_beta_map(base_beta_map, codes, factor):
    return {c: float(np.clip(base_beta_map[c] * factor, ELAST_BOUNDS[0], ELAST_BOUNDS[1])) for c in codes}


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()

    print("[1/7] 重建滚动有符号残差 ...")
    dc = load_inputs()
    panels = build_category_panels(dc)
    codes = sorted(panels)
    names = {c: panels[c]["name"] for c in codes}

    dm_metrics = pd.read_csv(TABLES / "p2_demand_cv_metrics.csv", encoding="utf-8-sig",
                             dtype={"cat_code": str})
    model_map = {
        c: dm_metrics.loc[(dm_metrics["cat_code"] == c) & (dm_metrics["is_champion"] == 1), "model"].iloc[0]
        for c in codes
    }
    cv_pred = build_signed_cv_residuals(panels, model_map)
    assert verify_cv_consistency(cv_pred, dm_metrics, model_map), "滚动残差重建与 2A 不一致"
    cv_pred.round(6).to_csv(TABLES / "p2_demand_cv_predictions.csv", index=False, encoding="utf-8-sig")
    resid_map = {c: cv_pred.loc[cv_pred["cat_code"] == c, "signed_residual"].to_numpy(float) for c in codes}
    print(f"      残差重建通过：6 品类 x 56 残差，合并 RMSE 与 2A 一致（<1e-6）")

    print("[2/7] 读取 2A 冻结输入 ...")
    d_fc = pd.read_csv(TABLES / "p2_demand_forecast.csv", encoding="utf-8-sig",
                       dtype={"cat_code": str}).sort_values(["cat_code", "date"])
    c_fc = pd.read_csv(TABLES / "p2_cost_forecast.csv", encoding="utf-8-sig",
                       dtype={"cat_code": str}).sort_values(["cat_code", "date"])
    el = pd.read_csv(TABLES / "p2_constrained_elasticity.csv", encoding="utf-8-sig",
                     dtype={"cat_code": str})
    mb = pd.read_csv(TABLES / "p2_markup_bounds.csv", encoding="utf-8-sig",
                     dtype={"cat_code": str})
    cv_lam = pd.read_csv(TABLES / "p2_elasticity_pooling_cv.csv", encoding="utf-8-sig")
    cat_loss, _ = read_attachment4()

    dmap, cmap = {}, {}
    for code in codes:
        g = d_fc[d_fc["cat_code"] == code]
        dmap[code] = {
            "D0": g["demand_forecast"].to_numpy(dtype=float),
            "lo80": g["lo80"].to_numpy(dtype=float), "hi80": g["hi80"].to_numpy(dtype=float),
        }
        g2 = c_fc[c_fc["cat_code"] == code]
        cmap[code] = {
            "c_point": g2["cost_forecast"].to_numpy(dtype=float),
            "lo80": g2["lo80"].to_numpy(dtype=float), "hi80": g2["hi80"].to_numpy(dtype=float),
        }

    beta_lam1000 = {
        c: float(el.loc[(el["cat_code"] == c) & (el["row_type"] == "category"), "beta_constrained"].iloc[0])
        for c in codes
    }
    mb_map = {}
    for _, r in mb.iterrows():
        mb_map[r["cat_code"]] = r
    loss_map = {
        r["cat_code"]: float(r["cat_avg_loss_pct"]) / 100.0
        for _, r in cat_loss.iterrows()
    }
    assert set(loss_map) == set(codes), "附件 4 品类损耗率与品类集不一致"

    cats = {}
    for code in codes:
        cats[code] = {
            "code": code, "name": names[code],
            "D0": dmap[code]["D0"], "resid": resid_map[code],
            "c_point": cmap[code]["c_point"], "c_lo80": cmap[code]["lo80"], "c_hi80": cmap[code]["hi80"],
            "loss": loss_map[code], "m_ref": float(mb_map[code]["m_ref_28d_median"]),
            "beta": beta_lam1000[code],
            "q05": float(mb_map[code]["m_q05"]), "q10": float(mb_map[code]["m_q10"]),
            "q90": float(mb_map[code]["m_q90"]), "q95": float(mb_map[code]["m_q95"]),
        }

    print("[3/7] 主优化 + 收敛复核（401 -> 801 点网格，>0.1% 继续加密）...")
    prev_profit = None
    prev_cells = None
    final_density = N_GRID_BASE
    conv_log = []
    cells_df = curves = None
    for n in [N_GRID_BASE, N_GRID_FINE, 1601, 3201]:
        cells_df, curves, st = solve_all(cats, codes, names, FORECAST_DATES, n)
        final_density = n
        if prev_profit is None:
            print(f"      网格 {n} 点：总利润={st['total_profit']:.2f}")
            prev_profit, prev_cells = st["total_profit"], cells_df
            continue
        rel = abs(st["total_profit"] - prev_profit) / abs(prev_profit)
        m_merge = cells_df[["cat_code", "date", "m_star", "q_star"]].merge(
            prev_cells[["cat_code", "date", "m_star", "q_star"]],
            on=["cat_code", "date"], suffixes=("", "_prev"))
        dm_chg = float((m_merge["m_star"] - m_merge["m_star_prev"]).abs().max())
        dq_chg = float((m_merge["q_star"] - m_merge["q_star_prev"]).abs().max())
        conv_log.append((n, rel, dm_chg, dq_chg))
        print(f"      网格 {n} 点：总利润={st['total_profit']:.2f}，相对变化={rel:.2e}"
              f"，最大 |Δm|={dm_chg:.2e}，最大 |Δq|={dq_chg:.2e}")
        if n >= N_GRID_FINE and rel <= CONV_TOL:
            break
        prev_profit, prev_cells = st["total_profit"], cells_df
    stats = {
        "total_profit": float(cells_df["expected_profit"].sum()),
        "boundary_hits": int((cells_df["boundary_hit"] == 1).sum()),
        "avg_fill_rate": float(cells_df["fill_rate"].mean()),
    }

    # 利润复算断言：expected_profit == price*expected_sales - cost*q（含损耗后口径）
    chk = cells_df["price"] * cells_df["expected_sales"] - cells_df["cost"] * cells_df["q_star"]
    assert np.allclose(chk.to_numpy(float), cells_df["expected_profit"].to_numpy(float),
                       rtol=1e-3, atol=1e-2), "期望利润复算不一致"
    assert (cells_df["q_star"] >= 0).all()
    assert (cells_df["q_star"] * (1 - cells_df["loss"]) >= 0).all()
    assert np.all(cells_df["m_lo"] <= cells_df["m_star"]) and np.all(cells_df["m_star"] <= cells_df["m_hi"])
    assert np.allclose(cells_df["price"].to_numpy(float), cells_df["m_star"] * cells_df["cost"],
                       rtol=1e-3, atol=1e-3), "price != m*cost（4 位舍入容差）"
    assert (cells_df["expected_unmet_demand"] >= -1e-9).all()
    assert (cells_df["expected_unsold_sellable"] >= -1e-9).all()
    print(f"      主策略：总期望利润={stats['total_profit']:.2f} 元，边界命中={stats['boundary_hits']}/42，"
          f"平均填充率={stats['avg_fill_rate']:.3f}，最终网格密度={final_density}")

    print("[4/7] 基线策略（m=m_ref, q=D0/(1-loss)）...")
    base_total, base_fill, base_df = baseline_profit(cats, codes)
    lift = (stats["total_profit"] - base_total) / abs(base_total)
    print(f"      基线总利润={base_total:.2f}，优化提升={lift:+.2%}")

    # 合并基线到主策略表（每格基线利润列）
    cells_df = cells_df.merge(
        base_df.rename(columns={"baseline_profit": "baseline_profit"})[["cat_code", "date", "baseline_profit"]],
        on=["cat_code", "date"], how="left",
    )
    cells_df["profit_lift_vs_baseline_pct"] = (
        (cells_df["expected_profit"] - cells_df["baseline_profit"]) / cells_df["baseline_profit"].abs() * 100.0
    ).round(2)
    # 42 行完整性与无重复键
    assert len(cells_df) == 6 * 7
    assert cells_df.duplicated(subset=["cat_code", "date"]).sum() == 0
    assert len(cells_df[cells_df["date"].isin(FORECAST_DATES)]) == 42
    cells_df.to_csv(TABLES / "p2_category_strategy.csv", index=False, encoding="utf-8-sig")

    print("[5/7] 敏感性（成本/需求/损耗/弹性/边界）...")
    # 重算 lambda 弹性场景
    rec_all = dc[dc["has_record"]].copy()
    rec_all["m"] = rec_all["avg_unit_price"] / rec_all["wholesale_wavg"]
    rec_all = rec_all.sort_values(["cat_code", "sale_date"]).reset_index(drop=True)
    lam_betas = {}
    lam_pools = {}
    for lam in (0, 10, 1000):
        pool, bm = elasticity_scenarios(rec_all, codes, lam)
        lam_betas[lam] = bm
        lam_pools[lam] = pool
    lam1000_scaled = {
        "beta_0.75x": scaled_beta_map(lam_betas[1000], codes, 0.75),
        "beta_1.25x": scaled_beta_map(lam_betas[1000], codes, 1.25),
    }

    sens_rows = []
    sens_rows.append({
        "dimension": "baseline", "scenario": "baseline", "param": "m=m_ref, q=D0/(1-loss)",
        "total_profit": round(base_total, 2), "profit_lift_vs_baseline_pct": 0.0,
        "boundary_hits": np.nan, "avg_fill_rate": round(base_fill, 6),
    })

    def run_sens(dimension, scenario, param, **kw):
        df, _, st = solve_all(cats, codes, names, FORECAST_DATES, final_density, **kw)
        # 同口径基线：该场景的成本/需求/损耗与优化一致（弹性与边界场景基线不变）。
        b_total, _, _ = baseline_profit(cats, codes,
                                        c_mode=kw.get("c_mode", "point"),
                                        demand_k=kw.get("demand_k", 1.0),
                                        loss_k=kw.get("loss_k", 1.0))
        return {
            "dimension": dimension, "scenario": scenario, "param": param,
            "total_profit": round(st["total_profit"], 2),
            "profit_lift_vs_baseline_pct": round((st["total_profit"] - b_total) / abs(b_total) * 100.0, 2),
            "boundary_hits": st["boundary_hits"], "avg_fill_rate": round(st["avg_fill_rate"], 6),
        }

    # 成本
    for mode, label in (("lo80", "cost_lo80"), ("point", "cost_point"), ("hi80", "cost_hi80")):
        sens_rows.append(run_sens("cost", label, f"c={mode}", c_mode=mode))
    # 需求水平
    for k in (0.9, 1.0, 1.1):
        sens_rows.append(run_sens("demand", f"demand_{k:.1f}x", f"D0*{k}", demand_k=k))
    # 损耗率
    for k in (0.8, 1.0, 1.2):
        sens_rows.append(run_sens("loss", f"loss_{k:.1f}x", f"loss*{k}", loss_k=k))
    # 弹性/池化
    for lam in (0, 10, 1000):
        sens_rows.append(run_sens("elasticity", f"lambda_{lam}", f"λ={lam}",
                                  beta_map=lam_betas[lam]))
    for name, bm in lam1000_scaled.items():
        sens_rows.append(run_sens("elasticity", name, name, beta_map=bm))
    # 价格边界
    sens_rows.append(run_sens("bounds", "bounds_main", "[q10,q90]", bounds_mode="main"))
    sens_rows.append(run_sens("bounds", "bounds_ext", "[q05,q95]", bounds_mode="extended"))

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(TABLES / "p2_profit_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 弹性场景明细表
    lam_rows = []
    cvrmse = dict(zip(cv_lam["lambda"], cv_lam["cv_rmse"]))
    for lam in (0, 10, 1000):
        row = lam_rows_of(lam, lam_pools[lam], lam_betas[lam], codes, names,
                          sens_df, base_total, cvrmse.get(lam))
        lam_rows.append(row)
    for name, bm in lam1000_scaled.items():
        row = lam_rows_of(name, None, bm, codes, names, sens_df, base_total, None)
        lam_rows.append(row)
    lam_df = pd.DataFrame(lam_rows)
    lam_df.to_csv(TABLES / "p2_elasticity_scenarios.csv", index=False, encoding="utf-8-sig")
    print(sens_df[["dimension", "scenario", "total_profit", "profit_lift_vs_baseline_pct",
                   "boundary_hits", "avg_fill_rate"]].to_string(index=False))

    print("[6/7] 绘图 ...")
    plt = setup_matplotlib()
    plot_optimal_strategy(cells_df, names, plt)
    plot_profit_surface(cats, codes, names, curves, cells_df, plt)
    plot_sensitivity(sens_df, plt)

    print("[7/7] 关键结论 ...")
    write_findings(cats, codes, names, cells_df, stats, base_total, lift, conv_log,
                   final_density, sens_df, lam_df, cv_lam, loss_map, beta_lam1000,
                   lam_pools, cat_loss)

    print("\n--- 主策略摘要 ---")
    for code in codes:
        g = cells_df[cells_df["cat_code"] == code]
        print(f"  {names[code]}：7日利润 {g['expected_profit'].sum():.1f} 元，"
              f"边界命中 {int((g['boundary_hit'] == 1).sum())}/7 日，"
              f"平均填充率 {g['fill_rate'].mean():.2f}")
    print(f"总期望利润={stats['total_profit']:.2f} 元；基线={base_total:.2f} 元；提升={lift:+.2%}")
    print(f"收敛网格={final_density}；边界命中={stats['boundary_hits']}/42")
    elapsed = time.perf_counter() - t0
    print(f"\n完成。耗时 {elapsed:.1f}s。")


def lam_rows_of(label, pool, bm, codes, names, sens_df, base_total, cvrmse):
    srow = sens_df[(sens_df["dimension"] == "elasticity")
                   & (sens_df["scenario"].isin([f"lambda_{label}" if isinstance(label, int) else label]))]
    if srow.empty:
        srow = sens_df[sens_df["scenario"] == (f"lambda_{label}" if isinstance(label, int) else label)]
    r = {
        "scenario": f"lambda_{label}" if isinstance(label, int) else label,
        "beta_pool": round(float(pool), 4) if pool is not None else np.nan,
        "cv_rmse": round(float(cvrmse), 6) if cvrmse is not None else np.nan,
    }
    for c in codes:
        r[f"beta_{names[c]}"] = round(bm[c], 4)
    if not srow.empty:
        r["total_profit"] = srow["total_profit"].iloc[0]
        r["profit_lift_vs_baseline_pct"] = srow["profit_lift_vs_baseline_pct"].iloc[0]
        r["boundary_hits"] = srow["boundary_hits"].iloc[0]
        r["avg_fill_rate"] = srow["avg_fill_rate"].iloc[0]
    return r


# ----------------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------------
def plot_optimal_strategy(cells_df, names, plt):
    codes = sorted(names)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, code in zip(axes, codes):
        g = cells_df[cells_df["cat_code"] == code].sort_values("date")
        x = np.arange(len(g))
        ax2 = ax.twinx()
        bars = ax.bar(x, g["q_star"], width=0.6, color="tab:blue", alpha=0.75, label="补货量 q (kg)")
        line = ax2.plot(x, g["price"], "o-", color="tab:red", lw=1.6, label="售价 p (元/kg)")
        ax.set_xticks(x); ax.set_xticklabels([d[5:] for d in g["date"]], fontsize=8)
        ax.set_ylabel("补货量 (kg)", color="tab:blue")
        ax2.set_ylabel("售价 (元/kg)", color="tab:red")
        ax.set_title(f"{names[code]}（{code[-4:]}）", fontsize=11)
        lns = [bars] + line
        ax.legend(lns, [l.get_label() for l in lns], fontsize=8, loc="upper left")
        for xi, q, b in zip(x, g["q_star"], g["boundary_hit"]):
            ax.annotate(f"{q:.0f}", (xi, q), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7, color="tab:blue")
            if b == 1:
                ax.plot(xi, g["q_star"].max() * 0.05, marker="*", color="orange", ms=9)
    fig.suptitle("六品类七日最优补货量与售价（★=价格贴边解）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES / "p2_optimal_strategy.png", dpi=150)
    plt.close(fig)


def plot_profit_surface(cats, codes, names, curves, cells_df, plt):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, code in zip(axes, codes):
        grid, curve = curves[code]
        ax.plot(grid, curve, lw=1.6, color="tab:blue")
        cd = cats[code]
        ax.axvline(cd["q10"], color="k", ls="--", lw=1, label="q10")
        ax.axvline(cd["q90"], color="k", ls="--", lw=1, label="q90")
        ax.axvline(cd["m_ref"], color="0.5", ls=":", lw=1.2, label="m_ref")
        g = cells_df[cells_df["cat_code"] == code]
        j = int(np.argmax(curve))
        ax.plot(grid[j], curve[j], "o", color="tab:red", ms=7, zorder=5)
        ax.annotate(f"m*={grid[j]:.3f}\n贴边" if g["boundary_hit"].all() else f"m*={grid[j]:.3f}",
                    (grid[j], curve[j]), textcoords="offset points", xytext=(8, 0), fontsize=8)
        # 逐日最优 m* 标记（红=边界、蓝=内点）
        for _, row in g.iterrows():
            y = curve[np.argmin(np.abs(grid - row["m_star"]))]
            col = "tab:red" if row["boundary_hit"] == 1 else "tab:blue"
            ax.scatter(row["m_star"], y, marker="|", s=60, color=col, zorder=4)
        ax.set_xlabel("加成 m"); ax.set_ylabel("7 日期望利润 (元)")
        ax.set_title(f"{names[code]}（{code[-4:]}）：利润曲线与最优位置", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("加成-利润曲线（竖线=搜索边界与 m_ref；红点=最优；红短竖=逐日贴边解）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES / "p2_profit_surface.png", dpi=150)
    plt.close(fig)


def plot_sensitivity(sens_df, plt):
    panels = [
        ("cost", "成本口径敏感性"),
        ("demand", "需求水平敏感性"),
        ("loss", "损耗率敏感性"),
        ("elasticity", "弹性/池化敏感性 (λ 与 ±25%)"),
        ("bounds", "价格边界敏感性"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = axes.ravel()
    for ax, (dim, title) in zip(axes, panels):
        sub = sens_df[sens_df["dimension"] == dim]
        ax.bar(sub["scenario"], sub["total_profit"], color="tab:blue", alpha=0.75)
        for xi, (tot, lift) in enumerate(zip(sub["total_profit"], sub["profit_lift_vs_baseline_pct"])):
            ax.annotate(f"{tot:.0f}\n{lift:+.1f}%", (xi, tot), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=7)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.set_ylabel("总期望利润 (元)")
    axes[-1].axis("off")
    axes[-1].text(0.05, 0.5, "柱高=总期望利润(元)；标注=总利润与相对同口径基线提升%\n"
                              "（成本/需求/损耗场景基线用该场景口径重算，弹性/边界场景基线=主基线）",
                  fontsize=10, va="center")
    fig.suptitle("问题 2B 敏感性：单因素对总期望利润的影响", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES / "p2_sensitivity.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 关键结论
# ----------------------------------------------------------------------------
def write_findings(cats, codes, names, cells_df, stats, base_total, lift, conv_log,
                   final_density, sens_df, lam_df, cv_lam, loss_map, beta_lam1000,
                   lam_pools, cat_loss):
    L = []
    L.append("# 问题 2B 关键结论（p2b_key_findings）\n")
    L.append("说明：为 2023-07-01..07-07 六品类给出逐日补货量与售价，在历史合理价格范围内最大化"
             "考虑需求不确定性与损耗后的期望利润。仅用 2023-06-30 及以前信息；固定 seed=42。\n")

    L.append("## 输入与口径\n")
    L.append("- 需求锚点 D0 = 2A 点预测，解释为近期基准定价 m_ref 下的需求锚点（非无条件因果需求）；"
             "需求响应 D_s(m)=max(0,D0+e_s)·(m/m_ref)^β，β 用 λ=1000 受约束部分池化弹性。")
    L.append("- 损耗率来自附件 4 品类平均（%）：" + "、".join(
        f"{names[c]} {loss_map[c]*100:.2f}%" for c in codes) + "。")
    L.append("- 主搜索边界 [q10,q90]；[q05,q95] 仅敏感性。日末未售无残值（保守假设），损耗不再乘入需求（无双重扣减）。")
    L.append("- 需求场景：每品类日使用该品类 56 个有符号滚动残差等概率叠加（`p2_demand_cv_predictions.csv`），"
             "重建合并 RMSE 与冠军与 2A 完全一致。\n")

    L.append("## 主策略（`p2_category_strategy.csv`，42 行）\n")
    L.append(f"- 总期望利润 **{stats['total_profit']:.2f} 元**；基线（m=m_ref、q=D0/(1-loss)）"
             f"**{base_total:.2f} 元**；提升 **{lift:+.2%}**。")
    L.append(f"- 价格边界命中 {stats['boundary_hits']}/42 个品类日（全部最优 m 贴 q90：给定弹性与搜索范围下的"
             f"边界解，不得称为无约束最优价格）。平均填充率 {stats['avg_fill_rate']:.3f}。")
    L.append("| 品类 | 7日利润(元) | 边界命中/7 | 平均m* | 平均填充率 |")
    L.append("|---|---|---|---|---|")
    for code in codes:
        g = cells_df[cells_df["cat_code"] == code]
        L.append(f"| {names[code]} | {g['expected_profit'].sum():.1f} | "
                 f"{int((g['boundary_hit']==1).sum())}/7 | {g['m_star'].mean():.3f} | "
                 f"{g['fill_rate'].mean():.3f} |")
    L.append("")

    L.append("## 求解与收敛\n")
    L.append(f"- m 主网格 {final_density} 等距点（含 q10/q90，m_ref 若在界内则插入）；给定 m 时 q 候选取 0 及各场景 "
             f"D_s/(1-loss) 断点（分段线性目标在断点取全局最优）。")
    L.append("- 收敛复核：401→801→…→%d 点。总利润相对变化：%s。最终采用 %d 点。" % (
        final_density,
        "；".join(f"{n}点:{rel:.1e}" for n, rel, _, _ in conv_log) if conv_log else "—",
        final_density))
    L.append("- 断言全部通过：q≥0、q(1-loss)≥0、m∈主边界、price=m·cost、期望利润=price·期望销量−cost·q 复算一致、"
             "场景级恒有 sales≤demand 且 sales≤q(1-loss)。\n")

    L.append("## 敏感性（`p2_profit_sensitivity.csv`，详见 `p2_elasticity_scenarios.csv`）\n")
    L.append("| 维度 | 场景 | 总利润(元) | 相对基线 | 边界命中 | 平均填充率 |")
    L.append("|---|---|---|---|---|---|")
    for _, r in sens_df.iterrows():
        L.append(f"| {r['dimension']} | {r['scenario']} | {r['total_profit']:.1f} | "
                 f"{r['profit_lift_vs_baseline_pct']:+.1f}% | "
                 f"{int(r['boundary_hits']) if pd.notna(r['boundary_hits']) else '—'} | "
                 f"{r['avg_fill_rate']:.3f} |")
    L.append("")
    L.append("- 弹性/λ：λ=0/10/1000 的受约束弹性重算后总利润几乎不变（λ=10 与 1000 验证 RMSE 仅差 0.000014，"
             "见 `p2_elasticity_pooling_cv.csv`），说明主策略对 λ 选择稳健；但全部品类最优 m 持续贴 q90，"
             "表明在给定弹性与搜索范围下涨价倾向是结构性的。")
    L.append("- 敏感性表「相对基线」为相对同口径基线的提升：成本/需求/损耗场景基线用该场景成本、需求、损耗重算，"
             "弹性与边界场景基线不变（m=m_ref 处需求响应与 β 无关）。"
             "成本/需求/损耗单因素变化总利润同步移动但方向与量级有限；边界扩展至 [q05,q95] 不改变贴边结论。\n")

    L.append("## 弹性场景（`p2_elasticity_scenarios.csv`）\n")
    L.append("| 场景 | beta_pool | 总利润(元) | 相对基线 | 边界命中 |")
    L.append("|---|---|---|---|---|")
    for _, r in lam_df.iterrows():
        L.append(f"| {r['scenario']} | {r['beta_pool']} | {r['total_profit']:.1f} | "
                 f"{r['profit_lift_vs_baseline_pct']:+.1f}% | {int(r['boundary_hits'])} |")
    L.append("- beta_0.75x / beta_1.25x 为对 λ=1000 各品类弹性按 ±25% 缩放（限幅 [-3.0,-0.05]）的场景，"
             "不重新估计池化弹性，故 `beta_pool`/`cv_rmse` 为 NaN（明确不适用）；其余场景同口径基线不变。")
    L.append("")

    L.append("## 边界命中与解释\n")
    for code in codes:
        g = cells_df[cells_df["cat_code"] == code]
        sides = g["boundary_side"].value_counts()
        desc = "、".join(f"{k}({v}日)" for k, v in sides.items()) if len(sides) else "无"
        L.append(f"- {names[code]}：{int((g['boundary_hit']==1).sum())}/7 日贴边（{desc}）。"
                 f"贴边解为给定弹性与搜索范围下的边界解，不解释为因果或全局经济最优。")
    L.append("")

    L.append("## 未做\n")
    L.append("- 未做跨品类联合约束、多目标（如缺货惩罚与利润权衡的显式权重）与整周联合补货；"
             "未开始问题 3。日末未售无残值的保守假设已在利润口径中体现。")
    L.append("")
    (TABLES / "p2b_key_findings.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
