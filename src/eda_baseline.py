# -*- coding: utf-8 -*-
"""
数据基线与第一轮 EDA（阶段 0）
================================

从项目根目录直接运行：

    python src/eda_baseline.py

读取四个原始附件（只读，不修改），统一字段名、日期类型、单品编码类型与单位，
量化数据质量问题，生成日粒度中间表与基础统计/图形。

输出：
    data/processed/daily_item_sales.csv        单品 x 日 粒度表（有记录日）
    data/processed/daily_category_sales.csv    品类 x 日 完整面板（含补零与可用性标记）
    results/tables/data_quality_report.csv     数据质量报告
    results/tables/data_dictionary.csv         数据字典
    results/tables/category_stats.csv          品类日销量描述统计
    results/figures/category_daily_sales.png   品类日销量时序
    results/figures/weekday_pattern.png        星期效应
    results/figures/category_distribution.png  品类销量分布

口径与约束（见 docs/DECISIONS.md、handoff/CURRENT_TASK.md）：
- 原始附件只读；清洗结果全部另存。
- 退货/负销量不删除：毛口径与净口径分别保留。
- 加权平均售价按毛销量加权；分母为零输出缺失值（NaN），不输出无穷。
- 批发价缺失不填充（全期均值禁用）；仅报告缺失并给出候选过去信息填补方式。
- 品类面板补齐完整日期 x 品类；补零时用 has_record/store_open 区分“真实零销量”
  与“无记录（可能未上架/停业）”。
- 本阶段不进行预测、弹性估计或补货优化；固定 seed=42（本脚本无随机性）。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 全局路径
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "23-c"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SEED = 42
np.random.seed(SEED)

# 单品编码统一补零宽度（附件 1/2/3 中均为 15 位数字，分类编码 10 位）
ITEM_CODE_WIDTH = 15
CAT_CODE_WIDTH = 10

SALE_DATE_START = pd.Timestamp("2020-07-01")
SALE_DATE_END = pd.Timestamp("2023-06-30")

for _d in (PROCESSED, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------
def norm_code(s: pd.Series, width: int) -> pd.Series:
    """将编码统一为固定宽度字符串（保留被 Excel 数值解析吃掉的前导零）。"""
    return (
        s.astype("Int64")
        .astype(str)
        .str.replace("<NA>", "", regex=False)
        .str.zfill(width)
    )


def cjk_font_ready() -> bool:
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "SimHei", "DengXian"):
        if candidate in names:
            return True
    return False


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if cjk_font_ready():
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian"]
        plt.rcParams["axes.unicode_minus"] = False
    return plt


# ----------------------------------------------------------------------------
# 读取与归一化
# ----------------------------------------------------------------------------
def read_attachment1() -> pd.DataFrame:
    """附件 1：单品—品类映射（251 个单品，6 个品类）。"""
    df = pd.read_excel(RAW / "附件1.xlsx")
    df = df.rename(
        columns={
            "单品编码": "item_code",
            "单品名称": "item_name",
            "分类编码": "cat_code",
            "分类名称": "cat_name",
        }
    )
    df["item_code"] = norm_code(df["item_code"], ITEM_CODE_WIDTH)
    df["cat_code"] = norm_code(df["cat_code"], CAT_CODE_WIDTH)
    return df


def read_attachment2() -> pd.DataFrame:
    """附件 2：销售流水（878503 条）。退货以负销量记录。"""
    df = pd.read_excel(RAW / "附件2.xlsx")
    df = df.rename(
        columns={
            "销售日期": "sale_date",
            "扫码销售时间": "scan_time",
            "单品编码": "item_code",
            "销量(千克)": "qty_kg",
            "销售单价(元/千克)": "unit_price",
            "销售类型": "sale_type",
            "是否打折销售": "is_discount",
        }
    )
    df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.normalize()
    df["scan_time"] = df["scan_time"].astype(str)
    df["item_code"] = norm_code(df["item_code"], ITEM_CODE_WIDTH)
    df["is_return"] = df["qty_kg"] < 0
    return df


def read_attachment3() -> pd.DataFrame:
    """附件 3：单品日批发价格。"""
    df = pd.read_excel(RAW / "附件3.xlsx")
    df = df.rename(
        columns={
            "日期": "price_date",
            "单品编码": "item_code",
            "批发价格(元/千克)": "wholesale_price",
        }
    )
    df["price_date"] = pd.to_datetime(df["price_date"]).dt.normalize()
    df["item_code"] = norm_code(df["item_code"], ITEM_CODE_WIDTH)
    return df


def read_attachment4():
    """附件 4：Sheet '平均损耗率(%)_小分类编码_不同值' 为 6 个品类平均损耗率，
    'Sheet1' 为 251 个单品损耗率。"""
    xl = pd.ExcelFile(RAW / "附件4.xlsx")
    cat = pd.read_excel(xl, sheet_name=xl.sheet_names[0])
    cat = cat.rename(
        columns={
            "小分类编码": "cat_code",
            "小分类名称": "cat_name",
            cat.columns[2]: "cat_avg_loss_pct",
        }
    )
    cat["cat_code"] = norm_code(cat["cat_code"], CAT_CODE_WIDTH)

    item = pd.read_excel(xl, sheet_name="Sheet1")
    item = item.rename(
        columns={
            "单品编码": "item_code",
            "单品名称": "item_name",
            "损耗率(%)": "loss_rate_pct",
        }
    )
    item["item_code"] = norm_code(item["item_code"], ITEM_CODE_WIDTH)
    return cat, item


# ----------------------------------------------------------------------------
# 数据质量检查
# ----------------------------------------------------------------------------
def build_quality_report(
    att1: pd.DataFrame,
    att2: pd.DataFrame,
    att3: pd.DataFrame,
    cat_loss: pd.DataFrame,
    item_loss: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    log: list[str] = []

    def rec(section: str, metric: str, value, unit: str = "", note: str = ""):
        rows.append(
            {
                "section": section,
                "metric": metric,
                "value": value,
                "unit": unit,
                "note": note,
            }
        )

    # --- 附件 1 -------------------------------------------------------------
    dup1 = att1.duplicated(subset=["item_code"]).sum()
    multi_cat = att1.groupby("item_code")["cat_code"].nunique()
    conflict = int((multi_cat > 1).sum())
    rec("att1", "rows", len(att1), "行", "单品—品类映射")
    rec("att1", "unique_items", att1["item_code"].nunique(), "个")
    rec("att1", "unique_categories", att1["cat_code"].nunique(), "个")
    rec("att1", "duplicate_item_code_rows", dup1, "行", "同一单品出现多行")
    rec("att1", "one_item_to_multi_category", conflict, "个", "同一单品映射到多个品类（应为 0）")
    rec("att1", "null_cells", int(att1.isna().sum().sum()), "格")
    rec("att1", "item_code_width", att1["item_code"].str.len().unique().tolist(), "位")
    rec("att1", "cat_code_width", att1["cat_code"].str.len().unique().tolist(), "位")

    # --- 附件 2 -------------------------------------------------------------
    rec("att2", "rows", len(att2), "行")
    rec("att2", "date_min", att2["sale_date"].min().date(), "")
    rec("att2", "date_max", att2["sale_date"].max().date(), "")
    rec("att2", "unique_dates", att2["sale_date"].nunique(), "天")
    rec("att2", "unique_items_sold", att2["item_code"].nunique(), "个")
    rec("att2", "null_cells", int(att2.isna().sum().sum()), "格")
    # 重复记录：全字段完全重复；业务键（含扫码时间）重复；以及同日期+扫码时间+单品的近似重复。
    # 扫码时间含毫秒，是交易事件最接近唯一标识的字段；若忽略它，同日同品同价多次销售会大量重复
    # （属正常多次购买，非错误），另在信息类指标中说明。
    full_dup = int(att2.duplicated().sum())
    biz_cols = ["sale_date", "scan_time", "item_code", "qty_kg", "unit_price", "sale_type", "is_discount"]
    biz_dup = int(att2.duplicated(subset=biz_cols).sum())
    rec("att2", "full_duplicate_rows", full_dup, "行", "7 列全字段完全重复")
    rec("att2", "business_key_duplicate_rows", biz_dup, "行", "业务键（含扫码时间，7 列）重复：" + "+".join(biz_cols))
    near_dup = int(att2.duplicated(subset=["sale_date", "scan_time", "item_code"]).sum())
    rec("att2", "same_date_scan_item_dup_rows", near_dup, "行", "同日期+扫码时间+单品重复（毫秒相同的两条记录，数量/价格可能不同）")
    rec("att2", "sale_rows", int((att2["sale_type"] == "销售").sum()), "条")
    rec("att2", "return_rows", int((att2["sale_type"] == "退货").sum()), "条")
    rec("att2", "negative_qty_rows", int((att2["qty_kg"] < 0).sum()), "条")
    rec("att2", "zero_qty_rows", int((att2["qty_kg"] == 0).sum()), "条")
    rec("att2", "discount_rows", int((att2["is_discount"] == "是").sum()), "条")
    rec(
        "att2",
        "discount_gross_qty_share",
        round(
            att2.loc[att2["is_discount"] == "是", "qty_kg"].clip(lower=0).sum()
            / att2.loc[att2["qty_kg"] > 0, "qty_kg"].sum(),
            4,
        ),
        "比值",
        "打折销量占毛销量比例",
    )
    rec("att2", "return_rows_discounted", int(((att2["sale_type"] == "退货") & (att2["is_discount"] == "是")).sum()), "条")
    rec("att2", "sales_type_sign_mismatch", int((((att2["sale_type"] == "退货") & (att2["qty_kg"] > 0)) | ((att2["sale_type"] == "销售") & (att2["qty_kg"] < 0))).sum()), "条", "退货标记与负销量是否一致（应为 0）")
    rec("att2", "unit_price_min", round(att2["unit_price"].min(), 3), "元/kg")
    rec("att2", "unit_price_max", round(att2["unit_price"].max(), 3), "元/kg")
    rec("att2", "unit_price_nonpositive", int((att2["unit_price"] <= 0).sum()), "条")
    rec("att2", "qty_min", round(att2["qty_kg"].min(), 3), "kg")
    rec("att2", "qty_max", round(att2["qty_kg"].max(), 3), "kg")

    # 异常售价：按单品分组的 Tukey 外限（1.5 IQR 之外）
    out = []
    for code, g in att2.groupby("item_code"):
        q1, q3 = g["unit_price"].quantile(0.25), g["unit_price"].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out.append(g[(g["unit_price"] < lo) | (g["unit_price"] > hi)])
    out_df = pd.concat(out) if out else att2.iloc[0:0]
    rec("att2", "unit_price_outliers_tukey", len(out_df), "条", "按单品 Tukey 1.5IQR 判定")
    rec("att2", "unit_price_outlier_share", round(len(out_df) / len(att2), 5), "比值")

    # 正销量异常：按单品稳健 Tukey 判定 + 全局 0.1%/99.9% 分位数（仅报告，不删除）
    pos = att2[att2["qty_kg"] > 0]
    qo = []
    for code, g in pos.groupby("item_code"):
        q1, q3 = g["qty_kg"].quantile(0.25), g["qty_kg"].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        qo.append(g[(g["qty_kg"] < lo) | (g["qty_kg"] > hi)])
    qo_df = pd.concat(qo) if qo else pos.iloc[0:0]
    q_p01, q_p999 = pos["qty_kg"].quantile(0.001), pos["qty_kg"].quantile(0.999)
    rec("att2", "positive_qty_rows", len(pos), "条", "正销量（毛销量）记录数")
    rec("att2", "qty_outliers_tukey", len(qo_df), "条", "正销量按单品 Tukey 1.5IQR 判定")
    rec("att2", "qty_outlier_share", round(len(qo_df) / len(pos), 5), "比值", "占正销量记录比")
    rec("att2", "qty_p01_pct", round(q_p01, 4), "kg", "正销量 0.1% 分位数（量级参考）")
    rec("att2", "qty_p999_pct", round(q_p999, 4), "kg", "正销量 99.9% 分位数（量级参考）")

    # 映射缺失：销售中出现但附件 1 无映射的单品
    miss_map = set(att2["item_code"]) - set(att1["item_code"])
    rec("att2", "sold_items_missing_in_att1", len(miss_map), "个")
    log.append(f"sold_items_missing_in_att1: {len(miss_map)}")

    # 从未销售的单品
    never_sold = set(att1["item_code"]) - set(att2["item_code"])
    rec("att1", "items_never_sold", len(never_sold), "个")
    log.append("items_never_sold sample: " + ", ".join(sorted(never_sold)[:8]))

    # 闭店日：完整日历内无任何销售的日期
    cal = pd.date_range(SALE_DATE_START, SALE_DATE_END, freq="D")
    sold_dates = set(att2["sale_date"])
    closed = sorted(set(cal) - sold_dates)
    rec("att2", "calendar_days", len(cal), "天")
    rec("att2", "store_open_days", len(sold_dates), "天")
    rec("att2", "closed_days", len(closed), "天", "完整日历中无任何销售记录的日期")
    rec("att2", "closed_day_list", ";".join(d.strftime("%Y-%m-%d") for d in closed), "日期")
    log.append(f"closed_days({len(closed)}): " + ", ".join(d.strftime("%Y-%m-%d") for d in closed))

    # --- 附件 3 -------------------------------------------------------------
    dup3 = att3.duplicated(subset=["price_date", "item_code"]).sum()
    rec("att3", "rows", len(att3), "行")
    rec("att3", "date_min", att3["price_date"].min().date(), "")
    rec("att3", "date_max", att3["price_date"].max().date(), "")
    rec("att3", "unique_dates", att3["price_date"].nunique(), "天")
    rec("att3", "unique_items", att3["item_code"].nunique(), "个")
    rec("att3", "duplicate_date_item_rows", dup3, "行", "同一天同一单品的重复批发价（应为 0）")
    rec("att3", "null_cells", int(att3.isna().sum().sum()), "格")
    rec("att3", "wholesale_price_min", round(att3["wholesale_price"].min(), 3), "元/kg")
    rec("att3", "wholesale_price_max", round(att3["wholesale_price"].max(), 3), "元/kg")
    rec("att3", "wholesale_price_nonpositive", int((att3["wholesale_price"] <= 0).sum()), "条")
    rec("att3", "wholesale_items_missing_in_att1", len(set(att3["item_code"]) - set(att1["item_code"])), "个")
    days_per_item = att3.groupby("item_code")["price_date"].nunique()
    rec("att3", "wholesale_days_per_item_median", int(days_per_item.median()), "天")
    rec("att3", "wholesale_days_per_item_min", int(days_per_item.min()), "天")
    rec("att3", "wholesale_days_per_item_max", int(days_per_item.max()), "天")

    # 批发价缺失：以“销售日该单品是否有当日批发价”口径衡量
    wh_key = set(zip(att3["price_date"], att3["item_code"]))
    sale_key = set(zip(att2["sale_date"], att2["item_code"]))
    missing_wh = sale_key - wh_key
    rec("att3", "sold_date_item_pairs", len(sale_key), "对", "(日期,单品) 去重")
    rec("att3", "sold_pairs_missing_wholesale", len(missing_wh), "对", "销售日缺失当日批发价")
    rec(
        "att3",
        "wholesale_rows_beyond_sales",
        len(wh_key - sale_key),
        "对",
        "有批发价但当日无该单品销售（可为次日备货参考）",
    )

    # --- 附件 4 -------------------------------------------------------------
    rec("att4", "category_rows", len(cat_loss), "行", "6 个品类平均损耗率")
    rec("att4", "category_loss_range", (round(cat_loss["cat_avg_loss_pct"].min(), 2), round(cat_loss["cat_avg_loss_pct"].max(), 2)), "%")
    rec("att4", "item_rows", len(item_loss), "行", "251 个单品损耗率")
    rec("att4", "item_loss_range", (round(item_loss["loss_rate_pct"].min(), 2), round(item_loss["loss_rate_pct"].max(), 2)), "%")
    rec("att4", "item_loss_negative", int((item_loss["loss_rate_pct"] < 0).sum()), "个")
    rec("att4", "item_loss_above_50", int((item_loss["loss_rate_pct"] > 50).sum()), "个")
    rec("att4", "cat_loss_code_missing_in_att1", len(set(cat_loss["cat_code"]) - set(att1["cat_code"])), "个")

    # 一致性：单品损耗率按品类聚合均值，与给定品类平均对比
    m = item_loss.merge(att1[["item_code", "cat_code"]], on="item_code", how="left")
    g = m.groupby("cat_code")["loss_rate_pct"].mean()
    cmp = pd.DataFrame(
        {
            "cat_avg_from_items": g.reindex(cat_loss["cat_code"]),
            "given_cat_avg": cat_loss.set_index("cat_code")["cat_avg_loss_pct"].reindex(g.index),
        }
    )
    cmp["abs_diff"] = (cmp["cat_avg_from_items"] - cmp["given_cat_avg"]).abs()
    maxdiff = cmp["abs_diff"].max(skipna=True)
    rec(
        "att4",
        "max_abs_diff_itemavg_vs_given",
        round(float(maxdiff), 3) if pd.notna(maxdiff) else np.nan,
        "pct",
        "单品损耗率按品类均值与给定品类平均的最大绝对差",
    )
    rec("att4", "loss_items_missing_mapping", int(m["cat_code"].isna().sum()), "个")

    report = pd.DataFrame(rows)
    return report, log


# ----------------------------------------------------------------------------
# 日粒度聚合
# ----------------------------------------------------------------------------
def build_daily_item_sales(att2: pd.DataFrame, att3: pd.DataFrame, att1: pd.DataFrame) -> pd.DataFrame:
    """单品 x 日 聚合（保留毛/净口径、退货、折扣），并连接当日批发价。"""
    d = att2.copy()
    d["amount"] = d["qty_kg"] * d["unit_price"]
    pos = d["qty_kg"] > 0
    d["gross_qty"] = d["qty_kg"].where(pos, 0.0)
    d["return_qty"] = (-d["qty_kg"]).where(~pos, 0.0)
    d["gross_amount"] = d["amount"].where(pos, 0.0)
    d["return_amount"] = (-d["amount"]).where(~pos, 0.0)
    d["is_disc"] = d["is_discount"] == "是"
    d["discount_qty"] = d["gross_qty"].where(d["is_disc"], 0.0)
    d["discount_amount"] = d["amount"].where(d["is_disc"] & pos, 0.0)

    grp = (
        d.groupby(["sale_date", "item_code"], observed=True)
        .agg(
            n_rows=("qty_kg", "size"),
            n_sale_rows=("is_return", lambda s: int((~s).sum())),
            n_return_rows=("is_return", lambda s: int(s.sum())),
            gross_qty=("gross_qty", "sum"),
            return_qty=("return_qty", "sum"),
            net_qty=("qty_kg", "sum"),
            gross_amount=("gross_amount", "sum"),
            return_amount=("return_amount", "sum"),
            net_amount=("amount", "sum"),
            discount_qty=("discount_qty", "sum"),
            discount_amount=("discount_amount", "sum"),
        )
        .reset_index()
    )
    # 加权平均售价 = 毛销售额 / 毛销量；毛销量为 0 时输出缺失值
    grp["avg_unit_price"] = np.where(
        grp["gross_qty"] > 0, grp["gross_amount"] / grp["gross_qty"], np.nan
    )

    out = grp.merge(
        att1[["item_code", "item_name", "cat_code", "cat_name"]],
        on="item_code",
        how="left",
    )
    out = out.merge(
        att3.rename(columns={"price_date": "sale_date"})[["sale_date", "item_code", "wholesale_price"]],
        on=["sale_date", "item_code"],
        how="left",
    )
    out["markup_ratio"] = np.where(
        out["wholesale_price"].notna() & out["avg_unit_price"].notna() & (out["wholesale_price"] > 0),
        out["avg_unit_price"] / out["wholesale_price"] - 1,
        np.nan,
    )
    out["has_record"] = True
    cols = [
        "sale_date", "item_code", "item_name", "cat_code", "cat_name",
        "n_rows", "n_sale_rows", "n_return_rows",
        "gross_qty", "return_qty", "net_qty",
        "gross_amount", "return_amount", "net_amount",
        "discount_qty", "discount_amount",
        "avg_unit_price", "wholesale_price", "markup_ratio", "has_record",
    ]
    return out[cols].sort_values(["sale_date", "item_code"]).reset_index(drop=True)


def build_daily_category_sales(
    daily_item: pd.DataFrame, att1: pd.DataFrame
) -> pd.DataFrame:
    """品类 x 日 完整面板：补齐日期 x 品类，用 has_record/store_open 标记可用性。"""
    g = daily_item.groupby(["sale_date", "cat_code", "cat_name"], observed=True).agg(
        n_rows=("n_rows", "sum"),
        n_sale_rows=("n_sale_rows", "sum"),
        n_return_rows=("n_return_rows", "sum"),
        gross_qty=("gross_qty", "sum"),
        return_qty=("return_qty", "sum"),
        net_qty=("net_qty", "sum"),
        gross_amount=("gross_amount", "sum"),
        return_amount=("return_amount", "sum"),
        net_amount=("net_amount", "sum"),
        discount_qty=("discount_qty", "sum"),
        discount_amount=("discount_amount", "sum"),
    ).reset_index()

    # 品类级加权平均售价 = 毛销售额/毛销量（有记录日）；0 分母输出缺失
    g["avg_unit_price"] = np.where(
        g["gross_qty"] > 0, g["gross_amount"] / g["gross_qty"], np.nan
    )
    # 品类级批发价代理：仅基于当日有批发价的单品，以其毛销量为权重的加权均值
    # 先在各单品-日行内计算 qty*wholesale，再按品类求和
    tmp = daily_item.assign(
        wprod=daily_item["gross_qty"] * daily_item["wholesale_price"].fillna(np.nan)
    )
    tmp["wqty"] = daily_item["gross_qty"].where(daily_item["wholesale_price"].notna(), 0.0)
    wsum = tmp.groupby(["sale_date", "cat_code"])[["wprod", "wqty"]].sum(min_count=1)
    wsum["wholesale_wavg"] = np.where(wsum["wqty"] > 0, wsum["wprod"] / wsum["wqty"], np.nan)
    g = g.merge(
        wsum.reset_index()[["sale_date", "cat_code", "wholesale_wavg"]],
        on=["sale_date", "cat_code"],
        how="left",
    )
    g["markup_ratio"] = np.where(
        g["wholesale_wavg"].notna() & g["avg_unit_price"].notna() & (g["wholesale_wavg"] > 0),
        g["avg_unit_price"] / g["wholesale_wavg"] - 1,
        np.nan,
    )

    # 完整面板：所有日历日 x 全部 6 品类
    cal = pd.date_range(SALE_DATE_START, SALE_DATE_END, freq="D")
    cats = att1[["cat_code", "cat_name"]].drop_duplicates("cat_code").sort_values("cat_code")
    full_idx = pd.MultiIndex.from_product([cal, cats["cat_code"]], names=["sale_date", "cat_code"])
    full = pd.DataFrame(index=full_idx).reset_index()
    full = full.merge(cats, on="cat_code", how="left")

    rec_days = g[["sale_date", "cat_code"]].copy()
    rec_days["has_record"] = True
    full = full.merge(rec_days, on=["sale_date", "cat_code"], how="left")
    full["has_record"] = full["has_record"].eq(True)

    out = full.merge(g.drop(columns=["cat_name"]), on=["sale_date", "cat_code"], how="left")
    # 口径：仅 has_record=True 的行保留聚合值；无记录行的所有度量列保持 NaN（不得补 0），
    # 以语义区分“真实零销量”与“无记录/未上架/停业”。store_open/has_record 仅作布尔标记。

    store_open = (
        out.groupby("sale_date")["has_record"]
        .transform("max")
        .astype(bool)
    )
    out["store_open"] = store_open
    cols = [
        "sale_date", "cat_code", "cat_name",
        "n_rows", "n_sale_rows", "n_return_rows",
        "gross_qty", "return_qty", "net_qty",
        "gross_amount", "return_amount", "net_amount",
        "discount_qty", "discount_amount",
        "avg_unit_price", "wholesale_wavg", "markup_ratio",
        "has_record", "store_open",
    ]
    return out[cols].sort_values(["sale_date", "cat_code"]).reset_index(drop=True)


def build_category_stats(daily_cat: pd.DataFrame) -> pd.DataFrame:
    """品类日销量描述统计（分布部分，供问题 1 使用）。"""
    rows = []
    for code, g in daily_cat.groupby(["cat_code", "cat_name"], observed=True):
        rec = g[g["has_record"]]
        v = rec["net_qty"]
        n_cal = len(g)
        # “零销量”只在记录日内定义；无记录日与全店闭店日单列，不混入零销量
        zero_days = int((rec["net_qty"] == 0).sum())
        no_record_days = int((~g["has_record"]).sum())
        store_closed_days = int((~g["store_open"]).sum())
        mean_v = float(v.mean())
        std_v = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        rows.append(
            {
                "cat_code": code[0],
                "cat_name": code[1],
                "record_days": len(rec),
                "calendar_days": n_cal,
                "zero_sales_days": zero_days,
                "zero_sales_rate_among_record_days": round(zero_days / len(rec), 4) if len(rec) > 0 else np.nan,
                "no_record_days": no_record_days,
                "no_record_rate_calendar": round(no_record_days / n_cal, 4),
                "store_closed_days": store_closed_days,
                "total_gross_qty_kg": round(float(rec["gross_qty"].sum()), 2),
                "total_net_qty_kg": round(float(rec["net_qty"].sum()), 2),
                "total_net_amount_yuan": round(float(rec["net_amount"].sum()), 2),
                "net_mean": round(mean_v, 3),
                "net_std": round(std_v, 3) if pd.notna(std_v) else np.nan,
                "net_cv": round(std_v / mean_v, 3) if (pd.notna(std_v) and mean_v != 0) else np.nan,
                "net_min": round(float(v.min()), 3),
                "net_q25": round(float(v.quantile(0.25)), 3),
                "net_median": round(float(v.median()), 3),
                "net_q75": round(float(v.quantile(0.75)), 3),
                "net_max": round(float(v.max()), 3),
                "net_skew": round(float(v.skew()), 3) if len(v) > 2 else np.nan,
                "avg_unit_price_mean": round(float(rec["avg_unit_price"].mean()), 3) if rec["avg_unit_price"].notna().any() else np.nan,
                "wholesale_wavg_mean": round(float(rec["wholesale_wavg"].mean()), 3) if rec["wholesale_wavg"].notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 图形
# ----------------------------------------------------------------------------
def plot_category_daily_sales(daily_cat: pd.DataFrame, plt, path: Path):
    fig, ax = plt.subplots(figsize=(12, 6))
    # 先画全店闭店日底纹，避免遮住折线
    closed = pd.unique(daily_cat.loc[~daily_cat["store_open"], "sale_date"])
    for d in closed:
        ax.axvspan(d, d + pd.Timedelta(days=1), color="0.88", alpha=0.6, lw=0)
    for (code, name), g in daily_cat.groupby(["cat_code", "cat_name"], observed=True):
        g = g.sort_values("sale_date")
        # 无记录日 net_qty 为 NaN：折线在 NaN 处断开，不显示为零需求
        ax.plot(g["sale_date"], g["net_qty"], lw=1.0, alpha=0.85, label=f"{name} ({code})")
    ax.set_title("品类日净销量时序（灰色竖条为闭店日；断点为无记录日，非零需求）")
    ax.set_xlabel("日期")
    ax.set_ylabel("日净销量（kg）")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weekday_pattern(daily_cat: pd.DataFrame, plt, path: Path):
    d = daily_cat[daily_cat["has_record"]].copy()
    d["weekday"] = d["sale_date"].dt.dayofweek  # 0=周一
    mean_by_wd = d.groupby(["cat_name", "weekday"])["net_qty"].mean().unstack("weekday")
    mean_by_wd.columns = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    fig, ax = plt.subplots(figsize=(11, 6))
    mean_by_wd.T.plot(kind="bar", ax=ax, alpha=0.85)
    ax.set_title("品类平均日净销量：星期效应（仅统计有记录日）")
    ax.set_xlabel("星期")
    ax.set_ylabel("平均日净销量（kg）")
    ax.legend(title="品类", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_category_distribution(daily_cat: pd.DataFrame, plt, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    data = [
        np.log1p(g.sort_values("sale_date")["net_qty"])
        for _, g in daily_cat[daily_cat["has_record"]].groupby("cat_name", observed=True)
    ]
    names = [n for n, _ in daily_cat[daily_cat["has_record"]].groupby("cat_name", observed=True)]
    axes[0].boxplot(data, tick_labels=names, showfliers=False)
    axes[0].set_title("品类日净销量分布（log1p 尺度，含记录日）")
    axes[0].set_ylabel("log1p(日净销量 kg)")

    zr = daily_cat.groupby("cat_name")["has_record"].agg(lambda s: (~s).sum() / len(s))
    axes[1].bar(zr.index, zr.values, alpha=0.85)
    axes[1].set_title("品类无记录日占比（缺货/未上架/停业）")
    axes[1].set_ylabel("无记录日占比")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()

    print("[1/6] 读取附件 ...")
    att1 = read_attachment1()
    att2 = read_attachment2()
    att3 = read_attachment3()
    cat_loss, item_loss = read_attachment4()
    print(f"  附件1 {att1.shape}, 附件2 {att2.shape}, 附件3 {att3.shape}, "
          f"附件4 品类{cat_loss.shape} 单品{item_loss.shape}")

    print("[2/6] 数据质量检查 ...")
    report, log = build_quality_report(att1, att2, att3, cat_loss, item_loss)
    report.to_csv(TABLES / "data_quality_report.csv", index=False, encoding="utf-8-sig")
    for line in log:
        print("  " + line)

    print("[3/6] 日粒度单品表 ...")
    daily_item = build_daily_item_sales(att2, att3, att1)
    daily_item.to_csv(PROCESSED / "daily_item_sales.csv", index=False, encoding="utf-8-sig")
    print(f"  daily_item_sales: {daily_item.shape}")

    print("[4/6] 日粒度品类完整面板 ...")
    daily_cat = build_daily_category_sales(daily_item, att1)
    daily_cat.to_csv(PROCESSED / "daily_category_sales.csv", index=False, encoding="utf-8-sig")
    print(f"  daily_category_sales: {daily_cat.shape}")

    print("[5/6] 品类描述统计 ...")
    cat_stats = build_category_stats(daily_cat)
    cat_stats.to_csv(TABLES / "category_stats.csv", index=False, encoding="utf-8-sig")

    print("[6/6] 绘图 ...")
    plt = setup_matplotlib()
    plot_category_daily_sales(daily_cat, plt, FIGURES / "category_daily_sales.png")
    plot_weekday_pattern(daily_cat, plt, FIGURES / "weekday_pattern.png")
    plot_category_distribution(daily_cat, plt, FIGURES / "category_distribution.png")

    # 数据字典（交付物辅助）
    dd = pd.DataFrame(
        [
            {"source_file": "附件1.xlsx", "sheet": "Sheet1", "canonical_name": "item_code", "source_name": "单品编码", "dtype": "str(15)", "description": "单品编码（补零统一 15 位）"},
            {"source_file": "附件1.xlsx", "sheet": "Sheet1", "canonical_name": "item_name", "source_name": "单品名称", "dtype": "str", "description": "单品名称"},
            {"source_file": "附件1.xlsx", "sheet": "Sheet1", "canonical_name": "cat_code", "source_name": "分类编码", "dtype": "str(10)", "description": "品类/小分类编码（6 个品类）"},
            {"source_file": "附件1.xlsx", "sheet": "Sheet1", "canonical_name": "cat_name", "source_name": "分类名称", "dtype": "str", "description": "品类名称"},
            {"source_file": "附件2.xlsx", "sheet": "Sheet1", "canonical_name": "sale_date", "source_name": "销售日期", "dtype": "datetime64[D]", "description": "销售日期（归一化到日）"},
            {"source_file": "附件2.xlsx", "sheet": "Sheet1", "canonical_name": "scan_time", "source_name": "扫码销售时间", "dtype": "str", "description": "扫码时间，保留原始字符串"},
            {"source_file": "附件2.xlsx", "sheet": "Sheet1", "canonical_name": "qty_kg", "source_name": "销量(千克)", "dtype": "float", "description": "销量 kg，退货为负值"},
            {"source_file": "附件2.xlsx", "sheet": "Sheet1", "canonical_name": "unit_price", "source_name": "销售单价(元/千克)", "dtype": "float", "description": "销售单价"},
            {"source_file": "附件2.xlsx", "sheet": "Sheet1", "canonical_name": "sale_type", "source_name": "销售类型", "dtype": "str", "description": "销售/退货"},
            {"source_file": "附件2.xlsx", "sheet": "Sheet1", "canonical_name": "is_discount", "source_name": "是否打折销售", "dtype": "str", "description": "是/否"},
            {"source_file": "附件3.xlsx", "sheet": "Sheet1", "canonical_name": "price_date", "source_name": "日期", "dtype": "datetime64[D]", "description": "批发价日期"},
            {"source_file": "附件3.xlsx", "sheet": "Sheet1", "canonical_name": "wholesale_price", "source_name": "批发价格(元/千克)", "dtype": "float", "description": "单品日批发价"},
            {"source_file": "附件4.xlsx", "sheet": "品类平均损耗率", "canonical_name": "cat_avg_loss_pct", "source_name": "平均损耗率(%)", "dtype": "float", "description": "品类平均损耗率 %"},
            {"source_file": "附件4.xlsx", "sheet": "Sheet1", "canonical_name": "loss_rate_pct", "source_name": "损耗率(%)", "dtype": "float", "description": "单品近期损耗率 %"},
        ]
    )
    dd.to_csv(TABLES / "data_dictionary.csv", index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - t0
    print("\n完成。耗时 {:.1f}s。".format(elapsed))
    print("输出文件：")
    for p in sorted(PROCESSED.iterdir()) + sorted(TABLES.iterdir()) + sorted(FIGURES.iterdir()):
        print(f"  {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
