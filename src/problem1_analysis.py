# -*- coding: utf-8 -*-
"""
问题 1：销量分布、时间规律与相互关系
=====================================

从项目根目录直接运行：

    python src/problem1_analysis.py

复用阶段 0 产物（data/processed/*.csv），不重新读取原始流水。

A. 品类销量分布：gross_qty 主口径 / net_qty 稳健口径，拟合 Normal/Lognormal/Gamma/Weibull，
   用 AIC 与 KS 距离比较（KS p 值因时间依赖仅作描述）。
B. 时间规律：星期指数、月份指数、robust STL（周期 7，缺失日仅对分解用时间插值，不写回）。
C. 品类间关系：共同有记录日上计算 原始 gross 的 Pearson/Spearman（raw_gross_*）与
   log1p(gross) 的 Pearson/Spearman（log1p_*）；log1p(gross) 对星期哑变量+线性/二次趋势+
   年度 Fourier(k=1,2) 残差化后计算 residual 相关（resid_log1p_*）；相关只解释为共同变化证据。
D. 单品层面：全部 246 个有销售单品的活动度；活跃单品（记录日>=180）两两残差 Spearman
   （共同记录日>=90）；前 30 单品残差相关热图。

相关结论不做因果/替代/互补的确定陈述。所有随机过程固定 seed=42（本脚本无随机性）。
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL

# ----------------------------------------------------------------------------
# 全局
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SEED = 42
np.random.seed(SEED)

CAT_DAILY = PROCESSED / "daily_category_sales.csv"
ITEM_DAILY = PROCESSED / "daily_item_sales.csv"

SALE_START = pd.Timestamp("2020-07-01")
SALE_END = pd.Timestamp("2023-06-30")

ACTIVE_MIN_DAYS = 180
ITEM_PAIR_MIN_COMMON = 90
TOP30_N = 30

WEEKDAY_LABELS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

DISTRIBUTIONS = ["normal", "lognormal", "gamma", "weibull"]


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


def load_inputs():
    dc = pd.read_csv(CAT_DAILY, parse_dates=["sale_date"], dtype={"cat_code": str})
    di = pd.read_csv(ITEM_DAILY, parse_dates=["sale_date"], dtype={"item_code": str, "cat_code": str})
    # 记录日（仅这些日子参与统计；无记录日不得当作零销量）
    cat_rec = dc[dc["has_record"]].copy()
    item_rec = di[di["has_record"]].copy()
    return cat_rec, item_rec


# ----------------------------------------------------------------------------
# A. 品类销量分布
# ----------------------------------------------------------------------------
def _fit_distribution(data: np.ndarray, name: str):
    """拟合单个分布，返回 (params, loglik, ks_stat, ks_p)。失败返回 None。"""
    try:
        if name == "normal":
            params = stats.norm.fit(data)
            ll = stats.norm.logpdf(data, *params).sum()
            ks_stat, ks_p = stats.kstest(data, "norm", args=tuple(params))
        elif name == "lognormal":
            params = stats.lognorm.fit(data, floc=0)
            ll = stats.lognorm.logpdf(data, *params).sum()
            ks_stat, ks_p = stats.kstest(data, "lognorm", args=tuple(params))
        elif name == "gamma":
            params = stats.gamma.fit(data, floc=0)
            ll = stats.gamma.logpdf(data, *params).sum()
            ks_stat, ks_p = stats.kstest(data, "gamma", args=tuple(params))
        elif name == "weibull":
            params = stats.weibull_min.fit(data, floc=0)
            ll = stats.weibull_min.logpdf(data, *params).sum()
            ks_stat, ks_p = stats.kstest(data, "weibull_min", args=tuple(params))
        else:
            raise ValueError(name)
        # 检查无效参数：尺度(scale=params[-1])必须>0；正支撑分布的形状参数也必须>0。
        # loc 允许为 0（lognormal/gamma/weibull 以 floc=0 拟合，是合法两参数化）。
        scale = float(params[-1])
        if not np.isfinite(scale) or scale <= 0:
            return None
        if name != "normal":
            shape = float(params[0])
            if not np.isfinite(shape) or shape <= 0:
                return None
        return params, float(ll), float(ks_stat), float(ks_p)
    except Exception:
        return None


def build_distribution_fits(cat_rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (code, name), g in cat_rec.groupby(["cat_code", "cat_name"], observed=True):
        for metric in ("gross_qty", "net_qty"):
            data = g[metric].to_numpy(dtype=float)
            data = data[data > 0]  # 正数支撑；阶段 0 已证记录日 gross 全为正
            fits = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for dist in DISTRIBUTIONS:
                    r = _fit_distribution(data, dist)
                    if r is not None:
                        fits[dist] = r
            if not fits:
                continue
            best = min(fits, key=lambda d: (2 * 2 - 2 * fits[d][1], fits[d][2]))
            for dist, (params, ll, ks_stat, ks_p) in fits.items():
                k = 2
                aic = 2 * k - 2 * ll
                rows.append(
                    {
                        "cat_code": code,
                        "cat_name": name,
                        "metric": metric,
                        "n_days": int(len(data)),
                        "distribution": dist,
                        "params_json": json.dumps([round(float(p), 4) for p in params]),
                        "aic": round(aic, 2),
                        "ks_distance": round(ks_stat, 4),
                        "ks_p_descriptive": round(ks_p, 5),
                        "is_best": int(dist == best),
                    }
                )
    return pd.DataFrame(rows)


def plot_distribution_fits(cat_rec, fits, plt, path: Path):
    # 每个品类 gross 的 4 条拟合曲线 + 直方图
    cats = sorted(cat_rec["cat_code"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    colors = {"normal": "tab:blue", "lognormal": "tab:orange", "gamma": "tab:green", "weibull": "tab:red"}
    for ax, code in zip(axes, cats):
        g = cat_rec[cat_rec["cat_code"] == code]
        name = g["cat_name"].iloc[0]
        data = g["gross_qty"].to_numpy(dtype=float)
        lo, hi = data.min(), np.quantile(data, 0.99)
        ax.hist(data, bins=60, density=True, alpha=0.4, color="0.6", range=(lo, hi))
        x = np.linspace(lo, hi, 400)
        fg = fits[(fits["cat_code"] == code) & (fits["metric"] == "gross_qty")]
        for dist in DISTRIBUTIONS:
            r = fg[fg["distribution"] == dist]
            if r.empty:
                continue
            params = json.loads(r["params_json"].iloc[0])
            if dist == "normal":
                pdf = stats.norm.pdf(x, *params)
            elif dist == "lognormal":
                pdf = stats.lognorm.pdf(x, *params)
            elif dist == "gamma":
                pdf = stats.gamma.pdf(x, *params)
            else:
                pdf = stats.weibull_min.pdf(x, *params)
            best = bool(r["is_best"].iloc[0])
            ax.plot(x, pdf, colors[dist], lw=2.4 if best else 1.0, ls="-" if best else "--",
                    label=f"{dist}" + ("*" if best else ""))
        ax.set_title(f"{name} ({code})", fontsize=10)
        ax.set_xlim(lo, hi)
    fig.suptitle("品类日毛销量分布与候选分布拟合（* 为 AIC 最优；gross_qty，记录日）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# B. 时间规律
# ----------------------------------------------------------------------------
def build_weekday_indices(cat_rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (code, name), g in cat_rec.groupby(["cat_code", "cat_name"], observed=True):
        overall = g["gross_qty"].mean()
        g = g.copy()
        g["wd"] = g["sale_date"].dt.dayofweek
        wd_mean = g.groupby("wd")["gross_qty"].mean()
        work_mean = g.loc[g["wd"] < 5, "gross_qty"].mean()
        week_mean = g.loc[g["wd"] >= 5, "gross_qty"].mean()
        lift = (week_mean / work_mean - 1) if work_mean > 0 else np.nan
        for wd in range(7):
            rows.append(
                {
                    "cat_code": code, "cat_name": name,
                    "weekday": wd, "weekday_label": WEEKDAY_LABELS[wd],
                    "mean_gross_kg": round(float(wd_mean.get(wd, np.nan)), 3),
                    "index_vs_overall": round(float(wd_mean.get(wd, np.nan) / overall), 4) if overall > 0 else np.nan,
                    "group": "weekday",
                }
            )
        rows.append({"cat_code": code, "cat_name": name, "weekday": -1, "weekday_label": "工作日(一~五)",
                     "mean_gross_kg": round(float(work_mean), 3), "index_vs_overall": round(float(work_mean / overall), 4) if overall > 0 else np.nan, "group": "workday"})
        rows.append({"cat_code": code, "cat_name": name, "weekday": -2, "weekday_label": "周末(六~日)",
                     "mean_gross_kg": round(float(week_mean), 3), "index_vs_overall": round(float(week_mean / overall), 4) if overall > 0 else np.nan, "group": "weekend"})
        rows.append({"cat_code": code, "cat_name": name, "weekday": -3, "weekday_label": "周末相对工作日提升率",
                     "mean_gross_kg": np.nan, "index_vs_overall": round(float(lift), 4), "group": "weekend_lift"})
    return pd.DataFrame(rows)


def build_month_indices(cat_rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (code, name), g in cat_rec.groupby(["cat_code", "cat_name"], observed=True):
        overall = g["gross_qty"].mean()
        g = g.copy()
        g["month"] = g["sale_date"].dt.month
        m = g.groupby("month")["gross_qty"].agg(["mean", "size"])
        for mo in range(1, 13):
            if mo in m.index:
                rows.append({
                    "cat_code": code, "cat_name": name, "month": mo,
                    "mean_gross_kg": round(float(m.loc[mo, "mean"]), 3),
                    "n_days": int(m.loc[mo, "size"]),
                    "index_vs_overall": round(float(m.loc[mo, "mean"] / overall), 4) if overall > 0 else np.nan,
                })
    return pd.DataFrame(rows)


def robust_stl_decompose(cat_rec: pd.DataFrame):
    """按品类做 robust STL(period=7)。缺失日仅对分解用线性时间插值，不写回，返回插值天数。"""
    cal = pd.date_range(SALE_START, SALE_END, freq="D")
    out = {}
    for code, g in cat_rec.groupby("cat_code", observed=True):
        s = g.set_index("sale_date")["gross_qty"].reindex(cal)
        n_interp = int(s.isna().sum())
        s_interp = s.interpolate(method="time")
        # 首尾若仍有 NaN（不应发生：首日即营业），用最近值填补以满足 STL
        s_interp = s_interp.ffill().bfill()
        res = STL(s_interp, period=7, robust=True).fit()
        trend = res.trend
        seasonal = res.seasonal
        out[code] = {
            "cal": cal,
            "orig": s,  # 保留 NaN 的原始毛销量（缺失日不进入原始滚动均值）
            "trend": trend,
            "seasonal": seasonal,
            "resid": res.resid,
            "interp_days": n_interp,
            "has_record": s.notna(),
        }
    return out


def plot_category_trend(cat_rec, decomp, plt, path: Path):
    cats = sorted(cat_rec["cat_code"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, code in zip(axes, cats):
        d = decomp[code]
        name = cat_rec.loc[cat_rec["cat_code"] == code, "cat_name"].iloc[0]
        cal = d["cal"]
        s_raw = d["orig"]  # 保留 NaN 的原始毛销量
        # 原始滚动均值：仅对记录日的原始 gross 滚动（缺失日不进入，窗口内至少 14 个记录日）
        roll = s_raw.rolling(28, min_periods=14).mean()
        ax.plot(cal, s_raw, color="0.7", lw=0.8, label="原始毛销量（记录日）")
        ax.plot(cal, roll, color="tab:blue", lw=1.5, label="原始毛销量 28 日滚动均值")
        ax.plot(cal, d["trend"], color="tab:red", lw=1.2, ls="--", label="STL trend")
        ax.set_title(f"{name} ({code})", fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("品类日毛销量：原始序列、28 日滚动均值与 robust STL 趋势（周期 7；缺失日仅分解用插值）")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weekday_month(wd, mo, plt, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    # 星期指数
    w = wd[wd["group"] == "weekday"].pivot(index="weekday", columns="cat_name", values="index_vs_overall")
    w.index = WEEKDAY_LABELS
    w.plot(kind="bar", ax=axes[0], alpha=0.85)
    axes[0].axhline(1.0, color="k", lw=1, ls=":")
    axes[0].set_title("星期指数（某星期平均 / 全期平均）")
    axes[0].set_ylabel("指数（全期均值=1）")
    axes[0].legend(fontsize=8)
    # 月份指数
    m = mo.pivot(index="month", columns="cat_name", values="index_vs_overall")
    m.plot(marker="o", ax=axes[1], ms=3)
    axes[1].axhline(1.0, color="k", lw=1, ls=":")
    axes[1].set_xticks(range(1, 13))
    axes[1].set_title("月份指数（某月平均 / 全期平均）")
    axes[1].set_ylabel("指数（全期均值=1）")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 残差化（仅用日期派生变量）
# ----------------------------------------------------------------------------
def design_matrix(dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    days = (dates - start).dt.days.to_numpy(dtype=float)
    wd = dates.dt.dayofweek.to_numpy()
    n = len(dates)
    return np.column_stack(
        [
            np.ones(n),
            (wd[:, None] == np.arange(6)).astype(float),  # 周一..周六哑变量，周日为基准
            days,
            days ** 2,
            np.sin(2 * np.pi * days / 365.25),
            np.cos(2 * np.pi * days / 365.25),
            np.sin(4 * np.pi * days / 365.25),
            np.cos(4 * np.pi * days / 365.25),
        ]
    )


def residualize(y: np.ndarray, dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    X = design_matrix(dates, start)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def _safe_spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


def _safe_pearson(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.pearsonr(a, b).statistic)


def _sign_reversal(a, b):
    """log1p 相关与残差相关符号相反（且均非零）记为 Spearman 符号反转。"""
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0
    if a == 0 or b == 0:
        return 0
    return int(np.sign(a) != np.sign(b))


# ----------------------------------------------------------------------------
# C. 品类间关系
# ----------------------------------------------------------------------------
def build_category_correlations(cat_rec: pd.DataFrame) -> pd.DataFrame:
    start = cat_rec["sale_date"].min()
    series = {}
    for (code, name), g in cat_rec.groupby(["cat_code", "cat_name"], observed=True):
        g = g.sort_values("sale_date")
        gross = g["gross_qty"].to_numpy(dtype=float)
        y = np.log1p(gross)
        resid = residualize(y, g["sale_date"], start)
        series[code] = {
            "name": name,
            "dates": g["sale_date"].to_numpy(),
            "gross": dict(zip(g["sale_date"].to_numpy(), gross)),
            "log1p": dict(zip(g["sale_date"].to_numpy(), y)),
            "resid": dict(zip(g["sale_date"].to_numpy(), resid)),
        }
    codes = sorted(series)
    rows = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            ci, cj = codes[i], codes[j]
            common = sorted(set(series[ci]["dates"]) & set(series[cj]["dates"]))
            if len(common) < 5:
                continue
            gi = np.array([series[ci]["gross"][d] for d in common])
            gj = np.array([series[cj]["gross"][d] for d in common])
            yi = np.array([series[ci]["log1p"][d] for d in common])
            yj = np.array([series[cj]["log1p"][d] for d in common])
            ri = np.array([series[ci]["resid"][d] for d in common])
            rj = np.array([series[cj]["resid"][d] for d in common])
            rows.append({
                "cat_i": ci, "cat_name_i": series[ci]["name"],
                "cat_j": cj, "cat_name_j": series[cj]["name"],
                "common_days": len(common),
                # 原始尺度 gross_qty 的相关
                "raw_gross_pearson": round(_safe_pearson(gi, gj), 4),
                "raw_gross_spearman": round(_safe_spearman(gi, gj), 4),
                # log1p(gross_qty) 的相关
                "log1p_pearson": round(_safe_pearson(yi, yj), 4),
                "log1p_spearman": round(_safe_spearman(yi, yj), 4),
                # 控制共同时间因素后（log1p 残差）的相关
                "resid_log1p_pearson": round(_safe_pearson(ri, rj), 4),
                "resid_log1p_spearman": round(_safe_spearman(ri, rj), 4),
            })
    df = pd.DataFrame(rows)
    # 绝对相关变化：控制共同时间因素后 |相关| 的增减
    df["delta_abs_spearman"] = (df["resid_log1p_spearman"].abs() - df["log1p_spearman"].abs()).round(4)
    df["sign_reversal_spearman"] = df.apply(
        lambda r: _sign_reversal(r["log1p_spearman"], r["resid_log1p_spearman"]), axis=1
    )
    return df


def _corr_matrix(corr: pd.DataFrame, codes, labels, key: str, plt, ax, vmin=-1.0, vmax=1.0):
    n = len(codes)
    M = np.full((n, n), np.nan)
    cmap_lookup = corr.set_index(["cat_i", "cat_j"])[key]
    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 1.0
            else:
                v = cmap_lookup.get((codes[i], codes[j]), cmap_lookup.get((codes[j], codes[i]), np.nan))
                M[i, j] = v
    im = ax.imshow(M, cmap="coolwarm", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(n):
        for j in range(n):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="black" if abs(M[i, j]) < 0.7 else "white")
    return im


def plot_category_corr(corr: pd.DataFrame, cat_rec, plt, path_raw: Path, path_resid: Path):
    name_of = cat_rec.groupby("cat_code")["cat_name"].first()
    codes = sorted(name_of.index)
    short = {c: c[-4:] for c in codes}
    labels = [f"{name_of[c]}（{short[c]}）" for c in codes]
    for key, path, title in (
        ("raw_gross_spearman", path_raw, "品类日毛销量 Spearman（原始尺度 gross_qty）"),
        ("resid_log1p_spearman", path_resid, "品类日毛销量 Spearman（log1p 残差：控制共同时间因素后）"),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        _corr_matrix(corr, codes, labels, key, plt, ax)
        ax.set_title(title, fontsize=10)
        fig.colorbar(ax.images[0], ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------
# D. 单品层面
# ----------------------------------------------------------------------------
def build_item_activity(item_rec: pd.DataFrame) -> pd.DataFrame:
    agg = (
        item_rec.groupby(["item_code", "item_name", "cat_code", "cat_name"], observed=True)
        .agg(
            record_days=("sale_date", "nunique"),
            first_date=("sale_date", "min"),
            last_date=("sale_date", "max"),
            total_gross_kg=("gross_qty", "sum"),
            total_net_kg=("net_qty", "sum"),
            mean_daily_gross=("gross_qty", "mean"),
            std_daily_gross=("gross_qty", "std"),
            med_daily_gross=("gross_qty", "median"),
            q25_daily_gross=("gross_qty", lambda s: s.quantile(0.25)),
            q75_daily_gross=("gross_qty", lambda s: s.quantile(0.75)),
            max_daily_gross=("gross_qty", "max"),
        )
        .reset_index()
    )
    # 品类毛销量（用于单品占品类比例）
    cat_gross = item_rec.groupby("cat_code")["gross_qty"].sum()
    agg["share_of_category_gross"] = (
        agg["total_gross_kg"] / agg["cat_code"].map(cat_gross)
    ).round(6)
    agg["active"] = (agg["record_days"] >= ACTIVE_MIN_DAYS).astype(int)
    # 分母 = 输入数据实际有销售记录的可观察日期数（不硬编码）
    store_open_days = item_rec["sale_date"].nunique()
    agg["activity_rate"] = (agg["record_days"] / store_open_days).round(4)
    cols = [
        "item_code", "item_name", "cat_code", "cat_name", "record_days",
        "first_date", "last_date", "total_gross_kg", "total_net_kg",
        "mean_daily_gross", "std_daily_gross", "med_daily_gross",
        "q25_daily_gross", "q75_daily_gross", "max_daily_gross",
        "share_of_category_gross", "activity_rate", "active",
    ]
    return agg[cols].sort_values("total_gross_kg", ascending=False).reset_index(drop=True)


def build_item_pair_correlations(activity: pd.DataFrame, item_rec: pd.DataFrame):
    active = activity[activity["active"] == 1]
    start = item_rec["sale_date"].min()
    series = {}
    for it in active["item_code"]:
        g = item_rec[item_rec["item_code"] == it].sort_values("sale_date")
        y = np.log1p(g["gross_qty"].to_numpy(dtype=float))
        resid = residualize(y, g["sale_date"], start)
        series[it] = {
            "name": g["item_name"].iloc[0],
            "cat": g["cat_code"].iloc[0],
            "dates": g["sale_date"].to_numpy(),
            "log1p": dict(zip(g["sale_date"].to_numpy(), y)),
            "resid": dict(zip(g["sale_date"].to_numpy(), resid)),
        }
    items = list(series)
    name_of = dict(zip(activity["item_code"], activity["item_name"]))
    cat_of = dict(zip(activity["item_code"], activity["cat_code"]))
    catname_of = dict(zip(activity["item_code"], activity["cat_name"]))
    rows = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            ai, aj = items[i], items[j]
            common = sorted(set(series[ai]["dates"]) & set(series[aj]["dates"]))
            if len(common) < ITEM_PAIR_MIN_COMMON:
                continue
            ri = np.array([series[ai]["resid"][d] for d in common])
            rj = np.array([series[aj]["resid"][d] for d in common])
            yi = np.array([series[ai]["log1p"][d] for d in common])
            yj = np.array([series[aj]["log1p"][d] for d in common])
            same = int(cat_of[ai] == cat_of[aj])
            rows.append({
                "item_i": ai, "item_name_i": name_of[ai], "cat_i": cat_of[ai], "cat_name_i": catname_of[ai],
                "item_j": aj, "item_name_j": name_of[aj], "cat_j": cat_of[aj], "cat_name_j": catname_of[aj],
                "same_category": same,
                "common_days": len(common),
                # Spearman 对单调变换不变，log1p 与原始尺度等价；这里明确命名避免歧义
                "log1p_spearman": round(_safe_spearman(yi, yj), 4),
                "resid_log1p_spearman": round(_safe_spearman(ri, rj), 4),
            })
    df = pd.DataFrame(rows)
    return df, series


def plot_item_corr_top30(pair_corr, activity, series, plt, path: Path):
    top = activity.sort_values("total_gross_kg", ascending=False).head(TOP30_N)["item_code"].tolist()
    n = len(top)
    M = np.full((n, n), np.nan)
    lookup = pair_corr.set_index(["item_i", "item_j"])["resid_log1p_spearman"]
    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 1.0
            else:
                ai, aj = top[i], top[j]
                v = lookup.get((ai, aj), lookup.get((aj, ai), np.nan))
                M[i, j] = v
    name_of = dict(zip(activity["item_code"], activity["item_name"]))
    labels = []
    for it in top:
        nm = name_of[it]
        if len(nm) > 8:
            nm = nm[:8] + "…"
        labels.append(f"{nm}·{it[-4:]}")
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(M, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    for i in range(n):
        for j in range(n):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}" if abs(M[i, j]) < 0.95 else "1.0",
                        ha="center", va="center", fontsize=5.5,
                        color="black" if abs(M[i, j]) < 0.6 else "white")
    ax.set_title(f"前 {TOP30_N} 单品残差(log1p) Spearman 相关（按毛销量排序；缺失对=共同日<{ITEM_PAIR_MIN_COMMON}）")
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_item_activity(activity, plt, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].hist(activity["record_days"], bins=25, alpha=0.8, color="0.55")
    axes[0].axvline(ACTIVE_MIN_DAYS, color="tab:red", lw=1.5, ls="--",
                    label=f"活跃阈值 {ACTIVE_MIN_DAYS} 天")
    axes[0].set_title(f"单品记录日数分布（n={len(activity)}）")
    axes[0].set_xlabel("记录天数")
    axes[0].set_ylabel("单品数")
    axes[0].legend(fontsize=9)
    top = activity.head(TOP30_N)
    colors = ["tab:orange" if a == 1 else "tab:blue" for a in top["active"]]
    axes[1].bar(range(len(top)), top["total_gross_kg"], color=colors)
    axes[1].set_xticks(range(len(top)))
    axes[1].set_xticklabels([f"…{it[-6:]}" for it in top["item_code"]], rotation=90, fontsize=7)
    axes[1].set_title(f"前 {TOP30_N} 单品总毛销量（橙=活跃）")
    axes[1].set_xlabel("单品")
    axes[1].set_ylabel("总毛销量（kg）")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 关键结论
# ----------------------------------------------------------------------------
def write_key_findings(fits, wd, mo, corr, activity, pair_corr, decomp, path: Path):
    lines = [
        "# 问题 1 关键结论（p1_key_findings）\n",
        "说明：相关均为共同观测上的描述性相关；不解释为因果、替代或互补的确定证据。\n",
    ]
    # 分布
    lines.append("## A. 品类销量分布\n")
    gross_best = fits[fits["metric"] == "gross_qty"].sort_values(["cat_code", "aic"])
    best_rows = gross_best.drop_duplicates("cat_code")
    for _, r in best_rows.iterrows():
        lines.append(
            f"- **{r['cat_name']}（gross）**：最佳分布 **{r['distribution']}**，AIC={r['aic']:.1f}，"
            f"KS 距离={r['ks_distance']:.3f}（见 `p1_category_distribution_fits.csv`、`p1_category_distribution_fits.png`）。"
        )
    n_total = len(best_rows)
    lines.append(f"- 共 {n_total} 个品类的 gross 主口径拟合完成；net 稳健口径同表可查。\n")

    # 时间规律
    lines.append("## B. 时间规律\n")
    lifts = wd[wd["group"] == "weekend_lift"][["cat_name", "index_vs_overall"]]
    lift_mean = float(lifts["index_vs_overall"].mean())
    wd_max = wd[(wd["group"] == "weekday")].loc[wd["group"] == "weekday"].copy()
    lines.append(f"- 周末相对工作日平均提升率（6 品类均值）**{lift_mean*100:+.1f}%**；各品类见 `p1_weekday_indices.csv`（group=weekend_lift）。")
    mo_winter = mo[mo["month"].isin([1, 2, 12])]["index_vs_overall"].mean()
    mo_summer = mo[mo["month"].isin([6, 7, 8])]["index_vs_overall"].mean()
    lines.append(f"- 冬月(1/2/12)平均月指数 {mo_winter:.2f}，夏月(6/7/8)平均月指数 {mo_summer:.2f}（见 `p1_month_indices.csv`、`p1_weekday_month_pattern.png`）。")
    interp = {code: d["interp_days"] for code, d in decomp.items()}
    lines.append(f"- robust STL(周期 7)：分解仅使用；缺失日按品类插值天数 {interp}（见 `p1_category_trend.png`）。趋势/周周期/季节分量已区分。\n")

    # 品类相关
    lines.append("## C. 品类间关系\n")
    c = corr.dropna(subset=["resid_log1p_spearman"]).copy()
    maxpair = c.sort_values("resid_log1p_spearman", key=abs, ascending=False).iloc[0]
    lines.append(f"- 品类对中绝对残差 Spearman 最高：**{maxpair['cat_name_i']} × {maxpair['cat_name_j']}** "
                 f"resid_log1p={maxpair['resid_log1p_spearman']:.3f}（log1p={maxpair['log1p_spearman']:.3f}），"
                 f"共同日 {maxpair['common_days']}（见 `p1_category_correlations.csv`、`p1_category_corr_residual.png`）。")
    n_atten = int((c["delta_abs_spearman"] < 0).sum())
    n_grow = int((c["delta_abs_spearman"] > 0).sum())
    n_const = int((c["delta_abs_spearman"] == 0).sum())
    att_pair = c.loc[c["delta_abs_spearman"].idxmin()]
    grow_pair = c.loc[c["delta_abs_spearman"].idxmax()]
    lines.append(f"- 按绝对相关变化（delta_abs_spearman = |resid_log1p| − |log1p|）：衰减 {n_atten} 对、增大 {n_grow} 对"
                 + (f"、持平 {n_const} 对" if n_const else "") + "。")
    lines.append(f"  - 绝对相关衰减最明显：**{att_pair['cat_name_i']} × {att_pair['cat_name_j']}** "
                 f"log1p={att_pair['log1p_spearman']:.3f} → resid_log1p={att_pair['resid_log1p_spearman']:.3f}，"
                 f"delta_abs_spearman={att_pair['delta_abs_spearman']:.4f}。")
    lines.append(f"  - 绝对相关增强最明显：**{grow_pair['cat_name_i']} × {grow_pair['cat_name_j']}** "
                 f"log1p={grow_pair['log1p_spearman']:.3f} → resid_log1p={grow_pair['resid_log1p_spearman']:.3f}，"
                 f"delta_abs_spearman={grow_pair['delta_abs_spearman']:.4f}。")
    rev = c[c["sign_reversal_spearman"] == 1]
    if len(rev):
        lines.append(f"- Spearman 符号反转对（log1p 与残差符号相反，共 **{len(rev)} 对**；符号反转不单独作为增强/衰减判断，按 delta_abs_spearman 衡量）：")
        for _, r in rev.iterrows():
            lines.append(f"  - {r['cat_name_i']} × {r['cat_name_j']}：log1p={r['log1p_spearman']:.3f} → "
                         f"resid_log1p={r['resid_log1p_spearman']:.3f}（|相关| {abs(r['log1p_spearman']):.3f} → {abs(r['resid_log1p_spearman']):.3f}，"
                         f"delta_abs={r['delta_abs_spearman']:.4f}）。")
    neg = c[c["resid_log1p_spearman"] < 0]
    lines.append(f"- 残差负相关对数 {len(neg)}；衰减与共同时间因素被控制后的结果一致，提示原相关部分由共同时间规律（星期/趋势/季节）解释，"
                 f"不构成确定因果、替代或互补结论。增强多为原弱相关/负相关在控制共同时间因素后方向转正。\n")

    # 单品
    lines.append("## D. 单品层面\n")
    n_active = int(activity["active"].sum())
    net_total = activity["total_net_kg"].sum()
    net_active = activity.loc[activity["active"] == 1, "total_net_kg"].sum()
    top30 = activity.sort_values("total_gross_kg", ascending=False).head(TOP30_N)
    gross_total = activity["total_gross_kg"].sum()
    lines.append(f"- 有销售单品 {len(activity)} 个；活跃单品（记录日≥{ACTIVE_MIN_DAYS}）**{n_active} 个**，"
                 f"净销量覆盖 **{net_active/net_total*100:.2f}%**（见 `p1_item_activity.csv`）。")
    lines.append(f"- 前 {TOP30_N} 单品毛销量覆盖 **{top30['total_gross_kg'].sum()/gross_total*100:.2f}%**（见 `p1_item_corr_top30.png`）。")
    npairs = len(pair_corr)
    lines.append(f"- 活跃单品两两残差(log1p) Spearman（共同日≥{ITEM_PAIR_MIN_COMMON}）共 **{npairs} 对**（见 `p1_item_pair_correlations.csv`）。")
    pc = pair_corr.dropna(subset=["resid_log1p_spearman"])
    strong = pc[pc["resid_log1p_spearman"].abs() >= 0.5]
    lines.append(f"- 残差 |Spearman|≥0.5 的单品对 **{len(strong)} 对**；分布见 `p1_item_pair_correlations.csv`。")
    if len(pc) > 0:
        top3 = pc.reindex(pc["resid_log1p_spearman"].abs().sort_values(ascending=False).index).head(3)
        lines.append("- 绝对残差相关最高的单品对（`p1_item_pair_correlations.csv`）：")
        for _, r in top3.iterrows():
            same = "同品类" if r["same_category"] else "跨品类"
            lines.append(f"  - {r['item_name_i']} × {r['item_name_j']}（{same}）resid_log1p={r['resid_log1p_spearman']:.3f}，共同日 {r['common_days']}。")
    # 前 30 热图空白格说明
    top30 = activity.sort_values("total_gross_kg", ascending=False).head(TOP30_N)["item_code"]
    sub = pc[(pc["item_i"].isin(top30)) & (pc["item_j"].isin(top30))]
    n_missing = TOP30_N * (TOP30_N - 1) // 2 - len(sub)
    lines.append(f"- 前 {TOP30_N} 单品两两中，共同日<{ITEM_PAIR_MIN_COMMON} 未纳入的有 **{n_missing} 对**（`p1_item_corr_top30.png` 中为空白格）。\n")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    cat_rec, item_rec = load_inputs()

    print("[1/7] A. 品类销量分布拟合 ...")
    fits = build_distribution_fits(cat_rec)
    fits.to_csv(TABLES / "p1_category_distribution_fits.csv", index=False, encoding="utf-8-sig")

    print("[2/7] B. 时间规律（星期/月份/STL） ...")
    wd = build_weekday_indices(cat_rec)
    wd.to_csv(TABLES / "p1_weekday_indices.csv", index=False, encoding="utf-8-sig")
    mo = build_month_indices(cat_rec)
    mo.to_csv(TABLES / "p1_month_indices.csv", index=False, encoding="utf-8-sig")
    decomp = robust_stl_decompose(cat_rec)

    print("[3/7] C. 品类间相关 ...")
    corr = build_category_correlations(cat_rec)
    corr.to_csv(TABLES / "p1_category_correlations.csv", index=False, encoding="utf-8-sig")

    print("[4/7] D. 单品活动度 ...")
    activity = build_item_activity(item_rec)
    activity.to_csv(TABLES / "p1_item_activity.csv", index=False, encoding="utf-8-sig")

    print("[5/7] D. 单品两两相关 ...")
    pair_corr, series = build_item_pair_correlations(activity, item_rec)
    pair_corr.to_csv(TABLES / "p1_item_pair_correlations.csv", index=False, encoding="utf-8-sig")

    print("[6/7] 绘图 ...")
    plt = setup_matplotlib()
    plot_distribution_fits(cat_rec, fits, plt, FIGURES / "p1_category_distribution_fits.png")
    plot_category_trend(cat_rec, decomp, plt, FIGURES / "p1_category_trend.png")
    plot_weekday_month(wd, mo, plt, FIGURES / "p1_weekday_month_pattern.png")
    plot_category_corr(corr, cat_rec, plt, FIGURES / "p1_category_corr_raw.png", FIGURES / "p1_category_corr_residual.png")
    plot_item_activity(activity, plt, FIGURES / "p1_item_activity.png")
    plot_item_corr_top30(pair_corr, activity, series, plt, FIGURES / "p1_item_corr_top30.png")

    print("[7/7] 关键结论 ...")
    write_key_findings(fits, wd, mo, corr, activity, pair_corr, decomp, TABLES / "p1_key_findings.md")

    # 关键数字打印
    n_active = int(activity["active"].sum())
    net_total = activity["total_net_kg"].sum()
    net_active = activity.loc[activity["active"] == 1, "total_net_kg"].sum()
    gross_total = activity["total_gross_kg"].sum()
    top30 = activity.sort_values("total_gross_kg", ascending=False).head(TOP30_N)
    print(f"  活跃单品: {n_active}（净覆盖 {net_active/net_total*100:.2f}%）| 前30毛覆盖 {top30['total_gross_kg'].sum()/gross_total*100:.2f}% | 单品对 {len(pair_corr)}")
    interp_total = sum(d["interp_days"] for d in decomp.values())
    print(f"  STL 插值天数合计: {interp_total}")

    elapsed = time.perf_counter() - t0
    print(f"\n完成。耗时 {elapsed:.1f}s。")


if __name__ == "__main__":
    main()
