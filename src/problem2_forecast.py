# -*- coding: utf-8 -*-
"""
问题 2A：品类级七日需求/批发成本预测与价格响应估计
=====================================================

从项目根目录运行：

    python src/problem2_forecast.py

复用阶段 0 产物 data/processed/daily_category_sales.csv（含 avg_unit_price /
wholesale_wavg / markup_ratio，均为品类日口径）。本阶段只做预测与价格响应估计，
不输出最终补货/定价方案（问题 2B / 问题 3 另行处理）。

A. 数据与缺失处理：需求目标 = 品类日 gross_qty（退货不进入需求）；
   has_record=False 不是零需求；规则日频模型在每折训练内部用纯过去信息填补
   （优先 t-7，否则截至 t-1 的同星期滚动中位数）；验证只在 has_record=True 评分。
B. 七日需求预测：seasonal_naive_7 / ETS(阻尼趋势+7日季节) / HistGB(滞后+滚动+
   星期+月份+Fourier)，8 个滚动原点逐折递归；冠军按 8 折合并 RMSE 最小（1% 内优先
   更简单模型）；冠军全历史重训预测 2023-07-01..07-07；经验型 80%/95% 对称绝对残差
   区间（P80/P95）。候选拟合失败显式记录并排除冠军，最终冠军重训失败即停止（非零退出）。
C. 七日批发成本预测：目标 wholesale_wavg，比较 seasonal-naive-7 与 ETS，同样 8×7
   滚动验证与无泄漏原则；说明该指标是按销售结构加权的批发成本代理。
D. 成本加成与需求响应：m = avg_unit_price / wholesale_wavg = 1 + markup_ratio。
   D1 品类单独 OLS + HAC(Newey-West lag=7) 诊断；D2 受约束部分池化弹性（lambda 用
   时间块验证选择，beta 在 [-3.0, -0.05]），用于后续优化。
E. 历史加成边界与参考加成 m_ref（最近 28 个记录日中位 m）。

所有随机过程固定 seed=42。不使用 2023-07-01 之后的信息，不随机打乱时间序列。
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

# ----------------------------------------------------------------------------
# 全局
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

CAT_DAILY = PROCESSED / "daily_category_sales.csv"

SEED = 42
np.random.seed(SEED)

SALE_START = pd.Timestamp("2020-07-01")
SALE_END = pd.Timestamp("2023-06-30")
FORECAST_START = pd.Timestamp("2023-07-01")
FORECAST_END = pd.Timestamp("2023-07-07")
HORIZON = 7

# 8 个滚动原点：每个原点预测未来 7 天；最后一折预测 2023-06-24..06-30。
LAST_ORIGIN = pd.Timestamp("2023-06-23")
ORIGINS = [LAST_ORIGIN - pd.Timedelta(days=7 * k) for k in range(8)]
ORIGIN_LABELS = {o: f"fold{k + 1}" for k, o in enumerate(ORIGINS)}

DEMAND_MODELS = ["seasonal_naive_7", "ets", "hgboost"]
COST_MODELS = ["seasonal_naive_7", "ets"]
# 简单性顺序：seasonal_naive_7 < ets < hgboost（RMSE 接近 1% 内时优先更简单模型）
SIMPLICITY = {"seasonal_naive_7": 0, "ets": 1, "hgboost": 2}

LAMBDAS = [0, 1, 10, 100, 1000]
ELAST_BOUNDS = (-3.0, -0.05)  # 需求随加成不增加的结构假设
HAC_LAGS = 7

ACTIVE_MIN_DAYS = 180  # 与问题 1 一致（本脚本不直接使用，保留注释说明口径一致）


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
# A. 数据与缺失处理
# ----------------------------------------------------------------------------
def load_inputs() -> pd.DataFrame:
    dc = pd.read_csv(CAT_DAILY, parse_dates=["sale_date"], dtype={"cat_code": str})
    return dc


def build_category_panels(dc: pd.DataFrame) -> dict:
    """每个品类：gross/cost/record 三条全日历序列（1095 天），record 为 bool 掩码。"""
    panels = {}
    meta = dc[["cat_code", "cat_name"]].drop_duplicates("cat_code").sort_values("cat_code")
    for code, name in meta.values:
        g = dc[dc["cat_code"] == code].set_index("sale_date").sort_index()
        panels[code] = {
            "name": name,
            "gross": g["gross_qty"],
            "cost": g["wholesale_wavg"],
            "record": g["has_record"].astype(bool),
        }
    return panels


def fill_past_only(series: pd.Series, window: int = 8) -> pd.Series:
    """对缺失日做纯过去信息填补：优先 t-7；否则截至 t-1 的同星期滚动中位数（最近
    window 个）；再无则用已处理部分的中位数。只使用 <= t-1 的信息，按时间顺序处理。
    series 必须为完整日历上按时间排序的 Series，NaN 表示缺失。"""
    out = series.copy()
    idx = out.index
    values = out.to_numpy(dtype=float)
    n = len(values)
    for t in range(n):
        if np.isfinite(values[t]):
            continue
        prev = t - HORIZON
        if prev >= 0 and np.isfinite(values[prev]):
            values[t] = values[prev]
            continue
        wd = idx[t].dayofweek
        # 同星期值（截至 t-1），取最近 window 个的中位数（滚动中位数）
        same = [
            values[k]
            for k in range(max(0, t - 250), t)
            if idx[k].dayofweek == wd and np.isfinite(values[k])
        ]
        if same:
            values[t] = float(np.median(same[-window:]))
            continue
        known = [v for v in values[:t] if np.isfinite(v)]
        values[t] = float(np.median(known)) if known else 0.0
    return pd.Series(values, index=idx)


# ----------------------------------------------------------------------------
# B/C. 预测模型
# ----------------------------------------------------------------------------
def naive_forecast(filled: pd.Series) -> np.ndarray:
    """seasonal naive：未来 7 天 = 训练期最后 7 天（即 t-7 的同星期值）。"""
    return np.maximum(0.0, filled.iloc[-HORIZON:].to_numpy(dtype=float))


def ets_forecast(filled: pd.Series) -> np.ndarray:
    """ETS：允许阻尼趋势 + 7 日季节项，在训练集内拟合。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ETSModel(
            filled,
            error="add",
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=HORIZON,
            initialization_method="estimated",
        )
        fit = model.fit(disp=False, maxiter=500)
        fc = np.asarray(fit.forecast(HORIZON))
    return np.maximum(0.0, fc)


def _feat_vec(hist: np.ndarray, off: int, wd: int, mo: int, days: int) -> np.ndarray:
    """为日期偏移 off（对应时刻 t）构造特征，只用 hist[:off]（即 <= t-1 的信息）。"""

    def lag(k):
        j = off - k
        return float(hist[j]) if j >= 0 else 0.0

    def roll(k, fn):
        j0 = max(0, off - k)
        seg = hist[j0:off]
        return float(fn(seg)) if len(seg) else 0.0

    return np.array(
        [
            lag(1), lag(7), lag(14), lag(28),
            roll(7, np.mean), roll(7, np.std),
            roll(28, np.mean), roll(28, np.std),
            float(wd), float(mo),
            np.sin(2 * np.pi * days / 365.25), np.cos(2 * np.pi * days / 365.25),
            np.sin(4 * np.pi * days / 365.25), np.cos(4 * np.pi * days / 365.25),
            float(days),
        ]
    )


def build_tree_data(filled: pd.Series, target_mask: np.ndarray, start: pd.Timestamp):
    """训练行 = 训练窗内 has_record=True 的日子；目标 = 记录日实际销量。
    特征只用 <= t-1 的已填补信息，避免目标泄漏。"""
    hist = filled.to_numpy(dtype=float)
    dates = filled.index
    X, y = [], []
    for off in range(len(hist)):
        if not target_mask[off]:
            continue
        t = dates[off]
        X.append(_feat_vec(hist, off, t.dayofweek, t.month, (t - start).days))
        y.append(hist[off])
    return np.asarray(X), np.asarray(y)


def hgboost_forecast(
    filled: pd.Series, target_mask: np.ndarray, start: pd.Timestamp,
    horizon: int = HORIZON,
) -> np.ndarray:
    """HistGradientBoosting 7 日递归预测：每天把上一日预测作为滞后喂回特征。"""
    X, y = build_tree_data(filled, target_mask, start)
    if len(X) < 50:
        return naive_forecast(filled)
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=10, l2_regularization=1.0, random_state=SEED,
    )
    model.fit(X, y)
    hist = filled.to_numpy(dtype=float).tolist()
    last_date = filled.index[-1]
    preds = []
    for k in range(horizon):
        t = last_date + pd.Timedelta(days=k + 1)
        off = len(hist)
        feat = _feat_vec(np.asarray(hist, dtype=float), off, t.dayofweek, t.month, (t - start).days)
        p = float(model.predict(feat.reshape(1, -1))[0])
        p = max(0.0, p)
        preds.append(p)
        hist.append(p)
    return np.asarray(preds)


def forecast_one(
    model: str, filled: pd.Series, train_rec: np.ndarray, start: pd.Timestamp,
    strict: bool = False,
):
    """返回 (preds, status)。status 记录 fit_status / fallback_model / error_type / error_msg。
    strict=False（滚动验证）：拟合失败返回 (全 NaN, failed status)，不静默回退、不以原模型名
    承载 naive 预测；strict=True（最终冠军全历史重训）：拟合失败直接抛出，脚本非零退出。"""
    status = {
        "fit_status": "ok",
        "fallback_model": None,
        "error_type": None,
        "error_msg": None,
    }
    if model == "seasonal_naive_7":
        return naive_forecast(filled), status
    try:
        if model == "ets":
            preds = ets_forecast(filled)
        elif model == "hgboost":
            preds = hgboost_forecast(filled, train_rec, start)
        else:
            raise ValueError(f"未知模型: {model}")
    except Exception as exc:  # 显式记录失败，绝不静默回退
        if strict:
            raise
        status["fit_status"] = "failed"
        status["error_type"] = type(exc).__name__
        status["error_msg"] = str(exc)[:200]
        return np.full(HORIZON, np.nan), status
    return preds, status


def pick_champion(merged_rmse: dict, model_names):
    """按 8 折合并 RMSE 选冠军；RMSE 接近 1% 内优先更简单模型。"""
    valid = {m: v for m, v in merged_rmse.items() if np.isfinite(v)}
    if not valid:
        return model_names[0], np.nan
    best = min(valid.values())
    cands = [
        m for m in model_names
        if np.isfinite(merged_rmse.get(m, np.nan)) and merged_rmse[m] <= best * 1.01
    ]
    cands.sort(key=lambda m: SIMPLICITY[m])
    return cands[0], best


def run_target_cv(panels: dict, target: str, model_names, origins, start: pd.Timestamp):
    """对 target ('gross'|'cost') 运行 8×7 滚动验证。
    返回 (metrics_df, champion, residuals, fold_resid, fill_total, fit_fail)。"""
    rows = []
    residuals = {}
    fold_resid = {}  # (code, model) -> list of per-fold |error| 数组（用于 leave-one-fold-out 覆盖率）
    fit_fail = {}    # (code, model) -> 失败折数
    merged_sq = {}
    merged_n = {}
    fill_total = 0
    skipped_dates = {}
    for code, p in panels.items():
        s, rec = p[target], p["record"]
        residuals[code] = {m: [] for m in model_names}
        for m in model_names:
            merged_sq[(code, m)] = 0.0
            merged_n[(code, m)] = 0
            fit_fail[(code, m)] = 0
            fold_resid[(code, m)] = []
        for fold, origin in enumerate(origins, start=1):
            train_slice = s.loc[:origin]
            fill_total += int(train_slice.isna().sum())
            filled = fill_past_only(train_slice)
            train_rec = rec.loc[:origin].to_numpy(dtype=bool)
            val_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON)
            actual = s.loc[val_dates]
            a = actual.to_numpy(dtype=float)
            valid = np.isfinite(a)
            n_valid = int(valid.sum())
            skip_dates = [d.strftime("%Y-%m-%d") for d in val_dates[~valid]]
            skipped_dates[(code, fold)] = ";".join(skip_dates) if skip_dates else "无跳过"
            for model in model_names:
                pred, status = forecast_one(model, filled, train_rec, start, strict=False)
                if status["fit_status"] == "failed":
                    fit_fail[(code, model)] += 1
                    rows.append(
                        {
                            "cat_code": code, "cat_name": p["name"],
                            "fold": fold, "origin_date": origin.date(),
                            "model": model,
                            "fit_status": "failed",
                            "error_type": status["error_type"],
                            "error_msg": status["error_msg"],
                            "n_valid": np.nan, "n_skipped": np.nan,
                            "skipped_dates": "拟合失败",
                            "mae": np.nan, "rmse": np.nan, "wape": np.nan,
                        }
                    )
                    continue
                e = a[valid] - pred[valid]
                if n_valid:
                    mae = float(np.mean(np.abs(e)))
                    rmse = float(np.sqrt(np.mean(e**2)))
                    wape = float(np.sum(np.abs(e)) / np.sum(np.abs(a[valid])))
                    residuals[code][model].extend(np.abs(e).tolist())
                    fold_resid[(code, model)].append(np.abs(e))
                    merged_sq[(code, model)] += float(np.dot(e, e))
                    merged_n[(code, model)] += n_valid
                else:
                    mae = rmse = wape = np.nan
                rows.append(
                    {
                        "cat_code": code, "cat_name": p["name"],
                        "fold": fold, "origin_date": origin.date(),
                        "model": model,
                        "fit_status": "ok",
                        "error_type": "无", "error_msg": "无",
                        "n_valid": n_valid, "n_skipped": HORIZON - n_valid,
                        "skipped_dates": skipped_dates[(code, fold)],
                        "mae": mae, "rmse": rmse, "wape": wape,
                    }
                )
    metrics = pd.DataFrame(rows)
    champion = {}
    for code, p in panels.items():
        # 参与冠军选择的 (品类, 模型) 必须有 8 个成功折；失败候选整模型排除。
        eligible = [m for m in model_names if fit_fail[(code, m)] == 0 and merged_n[(code, m)] > 0]
        if not eligible:
            champion[code] = {"model": None, "merged_rmse": np.nan}
            metrics.loc[metrics["cat_code"] == code, "merged_rmse"] = np.nan
            metrics.loc[metrics["cat_code"] == code, "is_champion"] = 0
            continue
        rmse_by = {
            m: np.sqrt(merged_sq[(code, m)] / merged_n[(code, m)])
            for m in eligible
        }
        champ, best_rmse = pick_champion(rmse_by, eligible)
        # 防护：冠军必须有 8 个成功折（上面已排除失败模型，此处为显式断言）
        assert fit_fail[(code, champ)] == 0, f"{code}/{champ} 存在失败的折但仍被选为冠军"
        champion[code] = {"model": champ, "merged_rmse": best_rmse}
        metrics.loc[metrics["cat_code"] == code, "merged_rmse"] = metrics.loc[
            metrics["cat_code"] == code, "model"
        ].map(lambda m: rmse_by.get(m, np.nan))
        metrics.loc[metrics["cat_code"] == code, "is_champion"] = (
            (metrics.loc[metrics["cat_code"] == code, "model"] == champ)
            & (metrics.loc[metrics["cat_code"] == code, "fit_status"] == "ok")
        ).astype(int)
    return metrics, champion, residuals, fold_resid, fill_total, fit_fail


def build_intervals(preds: np.ndarray, abs_resid: np.ndarray):
    """经验型 80%/95% 区间：对称绝对残差，半宽分别取冠军模型全部滚动验证 |error| 的
    P80/P95，下界截为 0。对称绝对残差区间下经验覆盖率约等于分位数本身（校准区间）。"""
    if len(abs_resid):
        q80 = float(np.percentile(abs_resid, 80))
        q95 = float(np.percentile(abs_resid, 95))
    else:
        q80 = q95 = 0.0
    lo80 = np.maximum(0.0, preds - q80)
    hi80 = preds + q80
    lo95 = np.maximum(0.0, preds - q95)
    hi95 = preds + q95
    return lo80, hi80, lo95, hi95


def final_forecast(panels, code, target, model, residuals, start: pd.Timestamp):
    p = panels[code]
    train = p[target].loc[:SALE_END]
    filled = fill_past_only(train)
    train_rec = p["record"].loc[:SALE_END].to_numpy(dtype=bool)
    # strict=True：冠军全历史重训失败直接抛出，脚本以非零码退出，绝不用其他模型替换。
    preds, status = forecast_one(model, filled, train_rec, start, strict=True)
    if status["fit_status"] != "ok":
        raise RuntimeError(f"{code}/{target} 冠军 {model} 全历史重训失败：{status['error_type']}")
    absr = np.asarray(residuals[code][model], dtype=float)
    lo80, hi80, lo95, hi95 = build_intervals(preds, absr)
    dates = pd.date_range(FORECAST_START, FORECAST_END)
    return dates, preds, lo80, hi80, lo95, hi95, int(len(absr))


def interval_calibration(panels, champion, residuals, fold_resid, target):
    """对每个品类/冠军模型报告滚动验证经验覆盖率（80%/95%）。
    within：同批样本覆盖率（对称绝对残差分位数下按构造等于 80%/95%，作为口径自检）；
    loo：leave-one-fold-out 覆盖率（用其余 7 折求分位数、作用于留出折），为真正的
    样本外校准诊断。返回 DataFrame（写 p2_interval_calibration.csv）。"""
    rows = []
    for code, p in panels.items():
        model = champion[code]["model"]
        if model is None:
            continue
        resid = np.asarray(residuals[code][model], dtype=float)
        if len(resid) == 0:
            continue
        q80 = float(np.percentile(resid, 80))
        q95 = float(np.percentile(resid, 95))
        cov_is80 = float(np.mean(resid <= q80))
        cov_is95 = float(np.mean(resid <= q95))
        fr = [f for f in fold_resid[(code, model)] if len(f)]
        loo80, loo95 = [], []
        for oi in range(len(fr)):
            others = np.concatenate([fr[oj] for oj in range(len(fr)) if oj != oi])
            if len(others) == 0:
                continue
            q80o = float(np.percentile(others, 80))
            q95o = float(np.percentile(others, 95))
            loo80.append(float(np.mean(fr[oi] <= q80o)))
            loo95.append(float(np.mean(fr[oi] <= q95o)))
        rows.append({
            "target": target, "cat_code": code, "cat_name": p["name"], "model": model,
            "n_resid": int(len(resid)),
            "q80": round(q80, 4), "q95": round(q95, 4),
            "cov_80_within": round(cov_is80, 4), "cov_95_within": round(cov_is95, 4),
            "cov_80_loo": round(float(np.mean(loo80)), 4) if loo80 else np.nan,
            "cov_95_loo": round(float(np.mean(loo95)), 4) if loo95 else np.nan,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 控制设计矩阵（问题 1 同款：星期哑变量 + 线性/二次趋势 + 年度 Fourier k=1,2）
# ----------------------------------------------------------------------------
def design_controls(dates, start: pd.Timestamp) -> np.ndarray:
    dates = pd.DatetimeIndex(dates)
    days = (dates - start).days.to_numpy(dtype=float)
    wd = dates.dayofweek.to_numpy()
    n = len(dates)
    return np.column_stack(
        [
            np.ones(n),
            (wd[:, None] == np.arange(6)).astype(float),  # 周一..周六哑变量，周日为基准
            days, days**2,
            np.sin(2 * np.pi * days / 365.25), np.cos(2 * np.pi * days / 365.25),
            np.sin(4 * np.pi * days / 365.25), np.cos(4 * np.pi * days / 365.25),
        ]
    )


# ----------------------------------------------------------------------------
# D. 成本加成与需求响应
# ----------------------------------------------------------------------------
def _log_col(x: pd.Series) -> np.ndarray:
    return np.log(x.to_numpy(dtype=float))


def unconstrained_elasticity(rec_all: pd.DataFrame, code: str, name: str) -> dict:
    """品类单独 OLS：log(gross) ~ controls + log(cost) + beta*log(m)，HAC(NW lag=7)。"""
    tr = rec_all[rec_all["cat_code"] == code]
    Xc = design_controls(tr["sale_date"], SALE_START)
    X = np.column_stack(
        [Xc, _log_col(tr["wholesale_wavg"]), _log_col(tr["m"])]
    )
    y = _log_col(tr["gross_qty"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    b = float(res.params[-1])
    se = float(res.bse[-1])
    ci_lo, ci_hi = (float(v) for v in np.asarray(res.conf_int())[-1])
    return {
        "cat_code": code, "cat_name": name,
        "n_obs": int(res.nobs),
        "beta_markup": round(b, 4),
        "se_hac": round(se, 4),
        "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
        "p_value": float(res.pvalues[-1]),
        "r_squared": round(float(res.rsquared), 4),
    }


def _cat_slope(ry: np.ndarray, rx: np.ndarray):
    sxx = float(np.dot(rx, rx))
    if sxx < 1e-12:
        return None, 0.0
    return float(np.dot(rx, ry) / sxx), sxx


def pool_betas(slopes, sxxs, lam: float, bounds=ELAST_BOUNDS):
    """部分池化：min sum_c SSE_c + lam * sum_c (beta_c - beta_pool)^2，边界 [-3,-0.05]。
    坐标下降：给定 pool，beta_c 为岭解；给定 beta_c，pool=均值。凸问题收敛到全局最优。"""
    beta_pool = float(np.mean([s for s in slopes if s is not None])) if any(s is not None for s in slopes) else bounds[0]
    beta_c = np.empty(len(slopes))
    for _ in range(100):
        for i, (s, sxx) in enumerate(zip(slopes, sxxs)):
            if s is None or sxx <= 1e-12:
                beta_c[i] = beta_pool
            else:
                beta_c[i] = float(np.clip((sxx * s + lam * beta_pool) / (sxx + lam), bounds[0], bounds[1]))
        new_pool = float(np.clip(np.mean(beta_c), bounds[0], bounds[1]))
        if abs(new_pool - beta_pool) < 1e-8:
            beta_pool = new_pool
            break
        beta_pool = new_pool
    return beta_pool, beta_c


def _fit_fold_slopes(rec_all, codes, origin) -> dict:
    """训练块（<=origin）内：残差化 log(gross) 与 log(m) 对 [controls, log(cost)]，
    返回各品类斜率、sxx 与残差化控制系数。"""
    train = rec_all[rec_all["sale_date"] <= origin]
    slopes, sxxs, bys, bxs = [], [], {}, {}
    for code in codes:
        tr = train[train["cat_code"] == code]
        Xf = np.column_stack([design_controls(tr["sale_date"], SALE_START), _log_col(tr["wholesale_wavg"])])
        yt = _log_col(tr["gross_qty"])
        xt = _log_col(tr["m"])
        by = np.linalg.lstsq(Xf, yt, rcond=None)[0]
        bx = np.linalg.lstsq(Xf, xt, rcond=None)[0]
        bys[code], bxs[code] = by, bx
        ry = yt - Xf @ by
        rx = xt - Xf @ bx
        s, sxx = _cat_slope(ry, rx)
        slopes.append(s)
        sxxs.append(sxx)
    return slopes, sxxs, bys, bxs


def pooling_cv(rec_all, origins, codes, lams) -> pd.DataFrame:
    """每个 lambda 的时间块验证 RMSE：模型仅用训练块拟合，验证块为 origin 后 7 天。"""
    val_dates_all = {
        o: pd.DatetimeIndex([o + pd.Timedelta(days=k) for k in range(1, HORIZON + 1)])
        for o in origins
    }
    out = []
    for lam in lams:
        tot_sq, tot_n = 0.0, 0
        for origin in origins:
            slopes, sxxs, bys, bxs = _fit_fold_slopes(rec_all, codes, origin)
            _, betas = pool_betas(slopes, sxxs, lam)
            vd = val_dates_all[origin]
            for code, beta in zip(codes, betas):
                val = rec_all[(rec_all["cat_code"] == code) & (rec_all["sale_date"].isin(vd))]
                if len(val) == 0:
                    continue
                Xv = np.column_stack([design_controls(val["sale_date"], SALE_START), _log_col(val["wholesale_wavg"])])
                yv = _log_col(val["gross_qty"])
                xv = _log_col(val["m"])
                yvr = yv - Xv @ bys[code]
                xvr = xv - Xv @ bxs[code]
                e = yvr - beta * xvr
                tot_sq += float(np.dot(e, e))
                tot_n += len(e)
        rmse = np.sqrt(tot_sq / tot_n) if tot_n else np.nan
        out.append({"lambda": lam, "cv_rmse": round(float(rmse), 6) if np.isfinite(rmse) else np.nan})
    df = pd.DataFrame(out)
    best = df.loc[df["cv_rmse"].idxmin()]
    df["is_chosen"] = (df["lambda"] == best["lambda"]).astype(int)
    return df


def final_pooled(rec_all, codes, lam):
    """全历史上以选中 lambda 拟合受约束弹性；slopes 即不受约束（残差化 OLS）对照。"""
    slopes, sxxs, _, _ = _fit_fold_slopes(rec_all, codes, pd.Timestamp("2099-12-31"))
    pool, betas = pool_betas(slopes, sxxs, lam)
    return pool, betas, slopes


# ----------------------------------------------------------------------------
# E. 加成边界与参考加成
# ----------------------------------------------------------------------------
def markup_bounds(rec_all, code, name) -> dict:
    tr = rec_all[rec_all["cat_code"] == code]
    m = tr["m"]
    q = m.quantile([0.05, 0.10, 0.50, 0.90, 0.95])
    recent = tr.tail(28)  # 最近 28 个记录日（已按日期排序）
    return {
        "cat_code": code, "cat_name": name,
        "n_record_days": int(len(tr)),
        "m_q05": round(float(q[0.05]), 4),
        "m_q10": round(float(q[0.10]), 4),
        "m_q50": round(float(q[0.50]), 4),
        "m_q90": round(float(q[0.90]), 4),
        "m_q95": round(float(q[0.95]), 4),
        "m_ref_28d_median": round(float(recent["m"].median()), 4),
        "avg_price_mean": round(float(tr["avg_unit_price"].mean()), 4),
        "avg_price_median": round(float(tr["avg_unit_price"].median()), 4),
        "wholesale_mean": round(float(tr["wholesale_wavg"].mean()), 4),
        "wholesale_median": round(float(tr["wholesale_wavg"].median()), 4),
        "discount_share": round(float(tr["discount_qty"].sum() / tr["gross_qty"].sum()), 4),
    }


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    dc = load_inputs()
    panels = build_category_panels(dc)
    codes = sorted(panels)
    names = {c: p["name"] for c, p in panels.items()}

    print("[1/8] 需求 8×7 滚动验证 ...")
    dm, dchamp, dresid, dfold, dfill, dfail = run_target_cv(panels, "gross", DEMAND_MODELS, ORIGINS, SALE_START)
    dm.to_csv(TABLES / "p2_demand_cv_metrics.csv", index=False, encoding="utf-8-sig")
    n_dfail = sum(1 for v in dfail.values() if v > 0)
    print(f"      需求模型拟合失败（品类,模型）计数：{n_dfail}")

    print("[2/8] 需求最终预测 2023-07-01..07-07 ...")
    drows = []
    for code in codes:
        model = dchamp[code]["model"]
        dates, preds, lo80, hi80, lo95, hi95, nint = final_forecast(panels, code, "gross", model, dresid, SALE_START)
        for d, p, l8, h8, l9, h9 in zip(dates, preds, lo80, hi80, lo95, hi95):
            drows.append({
                "cat_code": code, "cat_name": names[code], "date": d.date(),
                "model": model, "demand_forecast": round(float(p), 4),
                "lo80": round(float(l8), 4), "hi80": round(float(h8), 4),
                "lo95": round(float(l9), 4), "hi95": round(float(h9), 4),
                "interval_n": nint,
            })
    dfo = pd.DataFrame(drows)
    dfo.to_csv(TABLES / "p2_demand_forecast.csv", index=False, encoding="utf-8-sig")
    # 区间一致性断言：非负且嵌套 lo95<=lo80<=forecast<=hi80<=hi95
    for df, tname, fc_col in ((dfo, "需求", "demand_forecast"),):
        arr = df[["lo95", "lo80", fc_col, "hi80", "hi95"]].to_numpy(dtype=float)
        assert np.all(arr >= 0.0), f"{tname}预测区间出现负值"
        assert np.all(arr[:, 1] <= arr[:, 2]), f"{tname} lo80>forecast"
        assert np.all(arr[:, 0] <= arr[:, 1]), f"{tname} lo95>lo80"
        assert np.all(arr[:, 2] <= arr[:, 3]), f"{tname} forecast>hi80"
        assert np.all(arr[:, 3] <= arr[:, 4]), f"{tname} hi80>hi95"
    print("      需求区间断言通过：非负、lo95<=lo80<=forecast<=hi80<=hi95")

    print("[3/8] 成本 8×7 滚动验证 ...")
    cm, cchamp, cresid, cfold, cfill, cfail = run_target_cv(panels, "cost", COST_MODELS, ORIGINS, SALE_START)
    cm.to_csv(TABLES / "p2_cost_cv_metrics.csv", index=False, encoding="utf-8-sig")
    n_cfail = sum(1 for v in cfail.values() if v > 0)
    print(f"      成本模型拟合失败（品类,模型）计数：{n_cfail}")

    print("[4/8] 成本最终预测 2023-07-01..07-07 ...")
    crows = []
    for code in codes:
        model = cchamp[code]["model"]
        dates, preds, lo80, hi80, lo95, hi95, nint = final_forecast(panels, code, "cost", model, cresid, SALE_START)
        for d, p, l8, h8, l9, h9 in zip(dates, preds, lo80, hi80, lo95, hi95):
            crows.append({
                "cat_code": code, "cat_name": names[code], "date": d.date(),
                "model": model, "cost_forecast": round(float(p), 4),
                "lo80": round(float(l8), 4), "hi80": round(float(h8), 4),
                "lo95": round(float(l9), 4), "hi95": round(float(h9), 4),
                "interval_n": nint,
            })
    cfo = pd.DataFrame(crows)
    cfo.to_csv(TABLES / "p2_cost_forecast.csv", index=False, encoding="utf-8-sig")
    for df, tname, fc_col in ((cfo, "成本", "cost_forecast"),):
        arr = df[["lo95", "lo80", fc_col, "hi80", "hi95"]].to_numpy(dtype=float)
        assert np.all(arr >= 0.0), f"{tname}预测区间出现负值"
        assert np.all(arr[:, 1] <= arr[:, 2]), f"{tname} lo80>forecast"
        assert np.all(arr[:, 0] <= arr[:, 1]), f"{tname} lo95>lo80"
        assert np.all(arr[:, 2] <= arr[:, 3]), f"{tname} forecast>hi80"
        assert np.all(arr[:, 3] <= arr[:, 4]), f"{tname} hi80>hi95"
    print("      成本区间断言通过：非负、lo95<=lo80<=forecast<=hi80<=hi95")

    # 区间经验覆盖率（within 自检 + leave-one-fold-out 样本外校准）
    print("[4b] 区间经验覆盖率（within + leave-one-fold-out）...")
    dcal = interval_calibration(panels, dchamp, dresid, dfold, "demand")
    ccal = interval_calibration(panels, cchamp, cresid, cfold, "cost")
    cal_df = pd.concat([dcal, ccal], ignore_index=True)
    cal_df.to_csv(TABLES / "p2_interval_calibration.csv", index=False, encoding="utf-8-sig")
    print(cal_df[["target", "cat_name", "model", "n_resid", "cov_80_loo", "cov_95_loo"]].to_string(index=False))

    # 弹性与加成
    rec_all = dc[dc["has_record"]].copy()
    rec_all["m"] = rec_all["avg_unit_price"] / rec_all["wholesale_wavg"]
    rec_all = rec_all.sort_values(["cat_code", "sale_date"]).reset_index(drop=True)

    print("[5/8] D1 不受约束弹性（HAC）...")
    u_rows = [unconstrained_elasticity(rec_all, c, names[c]) for c in codes]
    u_df = pd.DataFrame(u_rows)
    u_df.to_csv(TABLES / "p2_unconstrained_elasticity.csv", index=False, encoding="utf-8-sig")

    print("[6/8] D2 部分池化弹性（lambda 时间块验证）...")
    cv_lam = pooling_cv(rec_all, ORIGINS, codes, LAMBDAS)
    cv_lam.to_csv(TABLES / "p2_elasticity_pooling_cv.csv", index=False, encoding="utf-8-sig")
    chosen_lam = int(cv_lam.loc[cv_lam["is_chosen"] == 1, "lambda"].iloc[0])
    pool, betas, slopes = final_pooled(rec_all, codes, chosen_lam)
    u_map = dict(zip(u_df["cat_code"], u_df["beta_markup"]))
    const_rows = []
    for c, beta, slope in zip(codes, betas, slopes):
        const_rows.append({
            "cat_code": c, "cat_name": names[c], "row_type": "category",
            "chosen_lambda": chosen_lam,
            "beta_unconstrained": round(float(u_map[c]), 4),
            "beta_ols_resid": round(float(slope), 4) if slope is not None else np.nan,
            "beta_constrained": round(float(beta), 4),
        })
    const_rows.append({
        "cat_code": "ALL", "cat_name": "共同斜率(beta_pool)", "row_type": "pool",
        "chosen_lambda": chosen_lam,
        # 对照：6 品类不受约束系数的简单均值（D1 与残差化 OLS 等价）
        "beta_unconstrained": round(float(np.mean([u_map[c] for c in codes])), 4),
        "beta_ols_resid": round(float(np.mean([s for s in slopes if s is not None])), 4),
        "beta_constrained": round(float(pool), 4),
    })
    const_df = pd.DataFrame(const_rows)
    const_df.to_csv(TABLES / "p2_constrained_elasticity.csv", index=False, encoding="utf-8-sig")

    print("[7/8] E 加成边界 ...")
    mb_rows = [markup_bounds(rec_all, c, names[c]) for c in codes]
    mb_df = pd.DataFrame(mb_rows)
    mb_df.to_csv(TABLES / "p2_markup_bounds.csv", index=False, encoding="utf-8-sig")

    print("[8/8] 绘图与关键结论 ...")
    plt = setup_matplotlib()
    plot_demand_cv_comparison(dm, plt)
    plot_forecast_figure(dfo, "demand", panels, plt, FIGURES / "p2_demand_forecast.png")
    plot_forecast_figure(cfo, "cost", panels, plt, FIGURES / "p2_cost_forecast.png")
    plot_elasticity_diagnostics(u_df, const_df, cv_lam, plt)
    plot_markup_response(rec_all, codes, betas, plt)
    write_key_findings(dm, dchamp, dfo, cm, cchamp, cfo, u_df, cv_lam, const_df, mb_df, dfill, cfill, FIGURES, n_dfail, n_cfail)

    # 关键数字打印
    print("\n--- 需求冠军模型 ---")
    for c in codes:
        print(f"  {names[c]}: {dchamp[c]['model']} (merged RMSE={dchamp[c]['merged_rmse']:.3f})")
    print("--- 成本冠军模型 ---")
    for c in codes:
        print(f"  {names[c]}: {cchamp[c]['model']} (merged RMSE={cchamp[c]['merged_rmse']:.3f})")
    print(f"--- D2 --- 选中 lambda={chosen_lam}, beta_pool={pool:.4f}")
    for c, b in zip(codes, betas):
        print(f"  {names[c]}: unconstrained={u_map[c]:+.3f} constrained={b:+.3f}")
    print(f"  需求填充缺失天数合计(8折x6品类)={dfill}，成本填充={cfill}")
    print(f"  模型拟合失败计数：需求 {n_dfail}，成本 {n_cfail}")
    elapsed = time.perf_counter() - t0
    print(f"\n完成。耗时 {elapsed:.1f}s。")


# ----------------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------------
def plot_demand_cv_comparison(dm, plt):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    cats = sorted(dm["cat_code"].unique())
    labels = [f"{dm.loc[dm['cat_code'] == c, 'cat_name'].iloc[0]}（{c[-4:]}）" for c in cats]
    width = 0.26
    x = np.arange(len(cats))
    for i, model in enumerate(DEMAND_MODELS):
        v = dm[dm["model"] == model].groupby("cat_code")["merged_rmse"].first()
        ax.bar(x + (i - 1) * width, [v.get(c, np.nan) for c in cats], width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("8 折合并 RMSE（kg/日）")
    ax.set_title("品类七日需求预测：三模型滚动验证 RMSE 对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "p2_demand_cv_comparison.png", dpi=150)
    plt.close(fig)


def plot_forecast_figure(fc_df, target, panels, plt, path):
    cats = sorted(panels)
    series_key = "gross" if target == "demand" else "cost"
    nrow, ncol = 2, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 9))
    axes = axes.ravel()
    tail = 120
    for ax, code in zip(axes, cats):
        p = panels[code]
        s = p[series_key]
        hist = s.iloc[-tail:]
        ax.plot(hist.index, hist.to_numpy(dtype=float), color="0.65", lw=1.0, label="历史（记录日）")
        sub = fc_df[fc_df["cat_code"] == code]
        d = pd.to_datetime(sub["date"])
        lo95, hi95 = sub["lo95"].to_numpy(), sub["hi95"].to_numpy()
        lo80, hi80 = sub["lo80"].to_numpy(), sub["hi80"].to_numpy()
        fc_col = "demand_forecast" if target == "demand" else "cost_forecast"
        fc = sub[fc_col].to_numpy(dtype=float)
        ax.fill_between(d, lo95, hi95, color="tab:orange", alpha=0.25, label="95% 经验区间")
        ax.fill_between(d, lo80, hi80, color="tab:orange", alpha=0.35, label="80% 经验区间")
        ax.plot(d, fc, color="tab:red", lw=1.6, marker="o", ms=4, label="预测点值")
        ax.set_title(f"{panels[code]['name']}（{code[-4:]}）", fontsize=10)
        ax.legend(fontsize=8)
    # 月级主刻度 + 旋转，避免六个子图日期标签重叠
    from matplotlib.dates import DateFormatter, MonthLocator
    for ax in axes:
        ax.xaxis.set_major_locator(MonthLocator())
        ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ylabel = "批发成本代理（元/kg）" if target == "cost" else "毛销量（kg/日）"
    fig.suptitle(f"品类七日{'成本' if target == 'cost' else '需求'}预测（2023-07-01..07-07）与经验区间", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_elasticity_diagnostics(u_df, const_df, cv_lam, plt):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cats = u_df["cat_code"].tolist()
    labels = [f"{r['cat_name']}（{r['cat_code'][-4:]}）" for _, r in u_df.iterrows()]
    # (a) 不受约束 + HAC CI
    ax = axes[0]
    x = np.arange(len(cats))
    y = u_df["beta_markup"].to_numpy()
    lo = u_df["ci_lo"].to_numpy()
    hi = u_df["ci_hi"].to_numpy()
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", capsize=4)
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.axhline(-0.05, color="tab:red", lw=1, ls="--", label="结构边界 -0.05")
    ax.axhline(-3.0, color="tab:red", lw=1, ls="--", label="结构边界 -3.0")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, fontsize=8)
    ax.set_ylabel("beta_c（log m）")
    ax.set_title("不受约束观察性弹性（HAC 95% CI）")
    ax.legend(fontsize=8)
    # (b) 受约束 vs 不受约束
    ax = axes[1]
    u_map = dict(zip(u_df["cat_code"], u_df["beta_markup"]))
    c_map = dict(zip(const_df[const_df["row_type"] == "category"]["cat_code"],
                     const_df[const_df["row_type"] == "category"]["beta_constrained"]))
    y_u = [u_map[c] for c in cats]
    y_c = [c_map[c] for c in cats]
    ax.plot(x, y_u, "o--", label="不受约束")
    ax.plot(x, y_c, "s-", label=f"受约束（lambda={const_df['chosen_lambda'].iloc[0]}）")
    ax.axhline(-0.05, color="tab:red", lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, fontsize=8)
    ax.set_ylabel("beta_c（log m）")
    ax.set_title("受约束部分池化弹性 vs 不受约束")
    ax.legend(fontsize=8)
    # (c) lambda 验证 RMSE（离散等距横轴，使 lambda=0 可见）
    ax = axes[2]
    lam_vals = cv_lam["lambda"].tolist()
    ax.plot(range(len(lam_vals)), cv_lam["cv_rmse"], "o-")
    ax.set_xticks(range(len(lam_vals)))
    ax.set_xticklabels([str(v) for v in lam_vals])
    ax.set_xlabel("lambda（离散取值）")
    ax.set_ylabel("验证 RMSE（log 残差尺度）")
    r10 = float(cv_lam.loc[cv_lam["lambda"] == 10, "cv_rmse"].iloc[0])
    r1000 = float(cv_lam.loc[cv_lam["lambda"] == 1000, "cv_rmse"].iloc[0])
    ax.set_title(f"lambda 时间块验证 RMSE（λ=1000 与 λ=10 仅差 {abs(r1000 - r10):.6f}）", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "p2_elasticity_diagnostics.png", dpi=150)
    plt.close(fig)


def plot_markup_response(rec_all, codes, betas, plt):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    beta_map = dict(zip(codes, betas))
    for ax, code in zip(axes, codes):
        tr = rec_all[rec_all["cat_code"] == code]
        Xf = np.column_stack([design_controls(tr["sale_date"], SALE_START), _log_col(tr["wholesale_wavg"])])
        yv = _log_col(tr["gross_qty"])
        xv = _log_col(tr["m"])
        ry = yv - Xf @ np.linalg.lstsq(Xf, yv, rcond=None)[0]
        rx = xv - Xf @ np.linalg.lstsq(Xf, xv, rcond=None)[0]
        b = beta_map[code]
        ax.scatter(rx, ry, s=6, alpha=0.4, color="0.5")
        xs = np.linspace(rx.min(), rx.max(), 50)
        ax.plot(xs, b * xs, color="tab:red", lw=1.5, label=f"受约束斜率 {b:+.3f}")
        ax.set_title(f"{rec_all.loc[rec_all['cat_code'] == code, 'cat_name'].iloc[0]}（{code[-4:]}）", fontsize=10)
        ax.legend(fontsize=8)
        if code == codes[0]:
            ax.set_xlabel("log(m) 残差")
            ax.set_ylabel("log(gross) 残差")
    fig.suptitle("控制共同时间因素与成本后的 log(m) 与 log(销量) 残差散点及受约束弹性线")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES / "p2_markup_response.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 关键结论
# ----------------------------------------------------------------------------
def write_key_findings(dm, dchamp, dfo, cm, cchamp, cfo, u_df, cv_lam, const_df, mb_df, dfill, cfill, figdir, n_dfail=0, n_cfail=0):
    codes = sorted(dchamp)
    cv10 = float(cv_lam.loc[cv_lam["lambda"] == 10, "cv_rmse"].iloc[0])
    cv1000 = float(cv_lam.loc[cv_lam["lambda"] == 1000, "cv_rmse"].iloc[0])
    lam_diff = abs(cv1000 - cv10)
    lines = [
        "# 问题 2A 关键结论（p2a_key_findings）\n",
        "说明：本阶段只做预测与价格响应估计，不输出最终补货/定价方案。所有预测与弹性估计均只用 2023-06-30 及以前信息。",
        "价格弹性为观察性响应（含价格内生性、商品组合与促销共同变化），不解释为因果弹性。\n",
    ]
    # 需求
    lines.append("## A. 七日需求预测（2023-07-01..07-07）\n")
    lines.append("| 品类 | 冠军模型 | 8折合并RMSE | 7日总量(kg) |")
    lines.append("|---|---|---|---|")
    for c in codes:
        name = dchamp[c]["name"] if isinstance(dchamp[c].get("name"), str) else dm.loc[dm["cat_code"] == c, "cat_name"].iloc[0]
        champ = dchamp[c]["model"]
        rmse = dchamp[c]["merged_rmse"]
        tot = dfo.loc[dfo["cat_code"] == c, "demand_forecast"].sum()
        lines.append(f"| {name} | {champ} | {rmse:.3f} | {tot:.1f} |")
    lines.append("")
    lines.append(f"- 滚动验证：8 个原点（2023-05-05..06-23 每周一个），每折预测 7 天，最后一折到 06-30；仅在记录日评分（跳过日期见 `p2_demand_cv_metrics.csv`）。")
    lines.append(f"- 缺失填补合计（8 折×6 品类训练窗）：{dfill} 个缺失日使用纯过去规则（优先 t-7，否则同星期滚动中位数）填充，仅用于规则日频模型。")
    lines.append(f"- 经验区间：对称绝对残差，半宽分别取该品类冠军模型全部滚动验证 |error| 的 P80/P95，下界截为 0；覆盖率见 `p2_interval_calibration.csv`（同批样本覆盖率按构造等于 80%/95%，另给 leave-one-fold-out 样本外覆盖率）。")
    lines.append(f"- 全表：`p2_demand_cv_metrics.csv`、`p2_demand_forecast.csv`；图形：`p2_demand_cv_comparison.png`、`p2_demand_forecast.png`。\n")

    # 成本
    lines.append("## B. 七日批发成本预测（2023-07-01..07-07）\n")
    lines.append("| 品类 | 冠军模型 | 8折合并RMSE | 第1日(元/kg) |")
    lines.append("|---|---|---|---|")
    for c in codes:
        name = dm.loc[dm["cat_code"] == c, "cat_name"].iloc[0]
        champ = cchamp[c]["model"]
        rmse = cchamp[c]["merged_rmse"]
        d1 = cfo.loc[(cfo["cat_code"] == c) & (cfo["date"].astype(str) == "2023-07-01"), "cost_forecast"].iloc[0]
        lines.append(f"| {name} | {champ} | {rmse:.3f} | {d1:.3f} |")
    lines.append("")
    lines.append(f"- 缺失填补合计（成本目标）：{cfill} 个缺失日按同样纯过去规则填充。")
    lines.append(f"- `wholesale_wavg` 是按当日有批发价单品以其毛销量加权的品类批发成本代理；未来商品组合变化会带来额外误差。")
    lines.append(f"- 全表：`p2_cost_cv_metrics.csv`、`p2_cost_forecast.csv`；图形：`p2_cost_forecast.png`。\n")

    # D1
    lines.append("## C. 价格响应（D1 不受约束诊断）\n")
    lines.append("| 品类 | n | beta_c(log m) | HAC se | 95% CI | p | R² |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in u_df.iterrows():
        lines.append(f"| {r['cat_name']} | {r['n_obs']} | {r['beta_markup']:+.4f} | {r['se_hac']:.4f} | "
                     f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {r['p_value']:.3g} | {r['r_squared']:.3f} |")
    n_pos = int((u_df["beta_markup"] > 0).sum())
    n_neg_insig = int(((u_df["beta_markup"] < 0) & (u_df["p_value"] >= 0.05)).sum())
    n_neg_sig = int(((u_df["beta_markup"] < 0) & (u_df["p_value"] < 0.05)).sum())
    lines.append(f"- 品类中 {n_pos} 个不受约束系数为正、{n_neg_sig} 个为显著为负、{n_neg_insig} 个为负但不显著。")
    lines.append("- 正系数或不显著必须解释为价格内生性、商品组合与促销共同变化的证据，不能直接用于利润最优化；受约束弹性见 D2。\n")

    # D2
    chosen = int(const_df["chosen_lambda"].iloc[0])
    pool_row = const_df[const_df["row_type"] == "pool"].iloc[0]
    lines.append("## D. 受约束部分池化弹性（D2，用于优化）\n")
    lines.append(f"- lambda 由时间块验证选择：**{chosen}**（验证 RMSE 见 `p2_elasticity_pooling_cv.csv`，图形 `p2_elasticity_diagnostics.png`）。")
    lines.append(f"- 注意：λ=1000 的验证 RMSE 与 λ=10 仅相差约 {lam_diff:.6f}，验证曲线近乎平坦、λ 选择不稳定；问题 2B 必须对弹性/λ 做敏感性分析。")
    lines.append(f"- 共同斜率 beta_pool = **{pool_row['beta_constrained']:.4f}**（所有弹性在 [-3.0, -0.05] 内）。")
    lines.append("| 品类 | 不受约束 | 受约束 |")
    lines.append("|---|---|---|")
    for _, r in const_df[const_df["row_type"] == "category"].iterrows():
        lines.append(f"| {r['cat_name']} | {r['beta_unconstrained']:+.4f} | {r['beta_constrained']:+.4f} |")
    lines.append(f"- 全表：`p2_constrained_elasticity.csv`。残差散点与受约束线：`p2_markup_response.png`。\n")

    # E
    lines.append("## E. 加成边界与参考加成（下一阶段价格搜索输入）\n")
    lines.append("| 品类 | m_q05 | m_q10 | m_q50 | m_q90 | m_q95 | m_ref(28记录日) | 折扣销量占比 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in mb_df.iterrows():
        lines.append(f"| {r['cat_name']} | {r['m_q05']:.3f} | {r['m_q10']:.3f} | {r['m_q50']:.3f} | "
                     f"{r['m_q90']:.3f} | {r['m_q95']:.3f} | {r['m_ref_28d_median']:.3f} | {r['discount_share']:.3f} |")
    lines.append(f"- m = avg_unit_price / wholesale_wavg = 1 + markup_ratio；分位数基于全部记录日。")
    lines.append(f"- 价格搜索将限制在历史 [q10, q90]，[q05, q95] 仅用于敏感性场景；本阶段不按边界取最大利润。")
    lines.append(f"- 全表：`p2_markup_bounds.csv`。\n")

    lines.append("## 可追溯性\n")
    lines.append(f"- 候选模型拟合失败计数：需求 {n_dfail} 个（品类,模型）、成本 {n_cfail} 个；正式运行应为 0，若非 0 见执行报告逐项说明。失败候选已从冠军选择中排除（8 成功折防护），不会以原模型名承载回退预测。")
    lines.append("- 每折/每候选均记录 `fit_status`（ok/failed）、`error_type`、`error_msg`，见两张 CV 指标表；冠军全历史重训失败即停止（非零退出），不静默换模型。\n")

    lines.append("## 未做\n")
    lines.append("- 未输出最终补货量、定价策略，未开始问题 3。")
    lines.append("")
    (TABLES / "p2a_key_findings.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
