"""Module khai phá tập phổ biến và luật kết hợp bằng thuật toán Apriori (Mlxtend)."""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

RULE_EXPORT_COLUMNS: list[str] = [
    "antecedents_str",
    "consequents_str",
    "rule_str",
    "antecedents_desc",
    "consequents_desc",
    "rule_desc",
    "antecedent support",
    "consequent support",
    "support",
    "confidence",
    "lift",
    "lift_interpretation",
    "leverage",
    "conviction",
]


def _format_itemset(
    itemset: frozenset[str] | set[str] | Sequence[str],
    product_lookup: Mapping[str, str] | None = None,
) -> str:
    sorted_items = sorted(str(item) for item in itemset)
    if product_lookup is None:
        return ", ".join(sorted_items)
    return " + ".join(product_lookup.get(item, item) for item in sorted_items)


def interpret_lift(lift_value: float, tol: float = 1e-6) -> str:
    """Giải thích ý nghĩa chỉ số Lift."""
    if lift_value > 1.0 + tol:
        return "Liên kết dương (Lift > 1)"
    if lift_value < 1.0 - tol:
        return "Liên kết âm (Lift < 1)"
    return "Độc lập (Lift = 1)"


def find_frequent_itemsets(
    basket_df: pd.DataFrame,
    min_support: float = 0.02,
    max_len: int | None = None,
    use_colnames: bool = True,
    low_memory: bool = True,
    product_lookup: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Tìm các tập sản phẩm phổ biến bằng thuật toán Apriori của Mlxtend.

    Args:
        basket_df: Ma trận nhị phân (hàng = hóa đơn, cột = sản phẩm, giá trị 0/1 hoặc bool).
        min_support: Ngưỡng độ hỗ trợ tối thiểu trong (0, 1].
        max_len: Độ dài tối đa của tập sản phẩm (None = không giới hạn).
        use_colnames: Hiển thị tên sản phẩm thay vì chỉ số cột.
        low_memory: Tối ưu bộ nhớ trong Mlxtend Apriori khi số sản phẩm lớn.
        product_lookup: Ánh xạ StockCode -> Description để sinh nhãn dễ đọc.

    Returns:
        DataFrame các tập phổ biến đã sắp xếp giảm dần theo support.
    """
    if not (0 < min_support <= 1):
        raise ValueError("min_support phải nằm trong khoảng (0, 1].")
    if max_len is not None and max_len < 1:
        raise ValueError("max_len phải >= 1 hoặc None.")

    if basket_df.empty:
        return pd.DataFrame(
            columns=["support", "itemsets", "length", "itemset_str", "itemset_desc"]
        )

    # Chuyển sang bool cho Mlxtend nhằm đạt hiệu năng tốt nhất và tránh cảnh báo deprecation
    bool_basket = basket_df.astype(bool)

    frequent_itemsets = apriori(
        bool_basket,
        min_support=min_support,
        use_colnames=use_colnames,
        max_len=max_len,
        low_memory=low_memory,
    )

    if frequent_itemsets.empty:
        return pd.DataFrame(
            columns=["support", "itemsets", "length", "itemset_str", "itemset_desc"]
        )

    result = frequent_itemsets.copy()
    result["length"] = result["itemsets"].apply(len)
    result["itemset_str"] = result["itemsets"].apply(lambda s: _format_itemset(s))
    result["itemset_desc"] = result["itemsets"].apply(
        lambda s: _format_itemset(s, product_lookup)
    )
    result = result.sort_values(
        by=["support", "length", "itemset_str"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return result


def experiment_min_support(
    basket_df: pd.DataFrame,
    support_thresholds: Sequence[float],
    max_len: int | None = None,
    low_memory: bool = True,
) -> pd.DataFrame:
    """Thử nghiệm thuật toán Apriori với nhiều ngưỡng min_support khác nhau."""
    rows: list[dict[str, float | int]] = []
    for threshold in sorted(support_thresholds):
        start = time.perf_counter()
        itemsets = find_frequent_itemsets(
            basket_df,
            min_support=threshold,
            max_len=max_len,
            low_memory=low_memory,
        )
        elapsed = time.perf_counter() - start

        if itemsets.empty:
            num_itemsets = 0
            max_found_len = 0
            len_1 = 0
            len_2 = 0
            len_3_plus = 0
        else:
            num_itemsets = len(itemsets)
            max_found_len = int(itemsets["length"].max())
            len_1 = int((itemsets["length"] == 1).sum())
            len_2 = int((itemsets["length"] == 2).sum())
            len_3_plus = int((itemsets["length"] >= 3).sum())

        rows.append(
            {
                "min_support": float(threshold),
                "num_itemsets": num_itemsets,
                "max_itemset_length": max_found_len,
                "num_len_1": len_1,
                "num_len_2": len_2,
                "num_len_3_plus": len_3_plus,
                "runtime_seconds": round(elapsed, 4),
            }
        )
    return pd.DataFrame(rows)


def mine_association_rules(
    frequent_itemsets: pd.DataFrame,
    metric: str = "confidence",
    min_threshold: float = 0.5,
    product_lookup: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Khai phá các luật kết hợp từ tập phổ biến bằng association_rules của Mlxtend."""
    if frequent_itemsets.empty or not (frequent_itemsets["itemsets"].apply(len) >= 2).any():
        return pd.DataFrame(columns=["antecedents", "consequents", *RULE_EXPORT_COLUMNS])

    rules = association_rules(
        frequent_itemsets[["support", "itemsets"]],
        metric=metric,
        min_threshold=min_threshold,
    )

    if rules.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", *RULE_EXPORT_COLUMNS])

    result = rules.copy()
    result["antecedents_str"] = result["antecedents"].apply(lambda s: _format_itemset(s))
    result["consequents_str"] = result["consequents"].apply(lambda s: _format_itemset(s))
    result["rule_str"] = result["antecedents_str"] + " -> " + result["consequents_str"]

    result["antecedents_desc"] = result["antecedents"].apply(
        lambda s: _format_itemset(s, product_lookup)
    )
    result["consequents_desc"] = result["consequents"].apply(
        lambda s: _format_itemset(s, product_lookup)
    )
    result["rule_desc"] = result["antecedents_desc"] + " -> " + result["consequents_desc"]
    result["lift_interpretation"] = result["lift"].apply(interpret_lift)

    result = result.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return result


def experiment_confidence_thresholds(
    frequent_itemsets: pd.DataFrame,
    confidence_thresholds: Sequence[float],
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """Thử nghiệm các ngưỡng Confidence khác nhau và thống kê chất lượng luật."""
    rows: list[dict[str, float | int]] = []
    for conf in sorted(confidence_thresholds):
        rules = mine_association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=conf,
        )
        if not rules.empty:
            pos_rules = rules[rules["lift"] > min_lift]
            rows.append(
                {
                    "min_confidence": float(conf),
                    "num_rules": int(len(rules)),
                    "num_positive_lift_rules": int(len(pos_rules)),
                    "mean_support": round(float(rules["support"].mean()), 6),
                    "mean_confidence": round(float(rules["confidence"].mean()), 6),
                    "mean_lift": round(float(rules["lift"].mean()), 4),
                    "max_lift": round(float(rules["lift"].max()), 4),
                }
            )
        else:
            rows.append(
                {
                    "min_confidence": float(conf),
                    "num_rules": 0,
                    "num_positive_lift_rules": 0,
                    "mean_support": 0.0,
                    "mean_confidence": 0.0,
                    "mean_lift": 0.0,
                    "max_lift": 0.0,
                }
            )
    return pd.DataFrame(rows)


def filter_meaningful_rules(
    rules_df: pd.DataFrame,
    min_support: float = 0.015,
    min_confidence: float = 0.5,
    min_lift: float = 1.2,
) -> pd.DataFrame:
    """Lọc các luật kết hợp có ý nghĩa: cân bằng Support, Confidence và Lift > 1."""
    if rules_df.empty:
        return rules_df.copy()

    filtered = rules_df[
        (rules_df["support"] >= min_support)
        & (rules_df["confidence"] >= min_confidence)
        & (rules_df["lift"] >= min_lift)
    ].copy()

    return filtered.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def prepare_itemsets_for_export(itemsets_df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn bị bảng tập phổ biến sạch để xuất CSV mở được bằng Excel."""
    if itemsets_df.empty:
        return pd.DataFrame(columns=["itemset_str", "itemset_desc", "length", "support"])
    cols = [c for c in ["itemset_str", "itemset_desc", "length", "support"] if c in itemsets_df.columns]
    out = itemsets_df[cols].copy()
    if "support" in out.columns:
        out["support"] = out["support"].round(6)
    return out


def prepare_rules_for_export(rules_df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn bị bảng luật kết hợp sạch để xuất CSV mở được bằng Excel."""
    if rules_df.empty:
        return pd.DataFrame(columns=RULE_EXPORT_COLUMNS)
    cols = [c for c in RULE_EXPORT_COLUMNS if c in rules_df.columns]
    out = rules_df[cols].copy()
    for col in ("antecedent support", "consequent support", "support", "confidence", "leverage"):
        if col in out.columns:
            out[col] = out[col].round(6)
    for col in ("lift", "conviction"):
        if col in out.columns:
            out[col] = out[col].round(4)
    return out
