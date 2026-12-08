"""Unit tests cho module src.visualization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.visualization import (
    plot_itemsets_by_min_support,
    plot_support_confidence_lift,
    plot_top_association_rules,
    plot_top_frequent_itemsets,
    plot_top_products,
    plot_transactions_over_time,
)


def test_all_plots_generate_valid_png_files(tmp_path: Path) -> None:
    top_products = pd.DataFrame(
        {
            "StockCode": ["A1", "B2"],
            "Description": ["Product A", "Product B"],
            "So_hoa_don": [120, 85],
        }
    )
    monthly = pd.DataFrame(
        {
            "Ky_thoi_gian": ["2011-01", "2011-02"],
            "So_hoa_don": [100, 140],
            "Tong_doanh_thu": [15000.0, 22000.0],
        }
    )
    itemsets = pd.DataFrame(
        {
            "itemset_str": ["A1, B2", "A1"],
            "itemset_desc": ["Product A + Product B", "Product A"],
            "length": [2, 1],
            "support": [0.15, 0.40],
        }
    )
    support_exp = pd.DataFrame(
        {
            "min_support": [0.02, 0.04],
            "num_itemsets": [50, 12],
            "num_len_2": [20, 3],
        }
    )
    rules = pd.DataFrame(
        {
            "rule_str": ["A1 -> B2"],
            "rule_desc": ["Product A -> Product B"],
            "support": [0.15],
            "confidence": [0.75],
            "lift": [2.5],
        }
    )

    outputs = [
        plot_top_products(top_products, tmp_path / "p1.png"),
        plot_transactions_over_time(monthly, tmp_path / "p2.png"),
        plot_top_frequent_itemsets(itemsets, tmp_path / "p3.png"),
        plot_itemsets_by_min_support(support_exp, tmp_path / "p4.png"),
        plot_support_confidence_lift(rules, tmp_path / "p5.png"),
        plot_top_association_rules(rules, tmp_path / "p6.png"),
    ]

    for path in outputs:
        assert path.exists()
        assert path.stat().st_size > 0


def test_all_plots_handle_empty_dataframes_gracefully(tmp_path: Path) -> None:
    empty_df = pd.DataFrame()

    outputs = [
        plot_top_products(empty_df, tmp_path / "e1.png"),
        plot_transactions_over_time(empty_df, tmp_path / "e2.png"),
        plot_top_frequent_itemsets(empty_df, tmp_path / "e3.png"),
        plot_itemsets_by_min_support(empty_df, tmp_path / "e4.png"),
        plot_support_confidence_lift(empty_df, tmp_path / "e5.png"),
        plot_top_association_rules(empty_df, tmp_path / "e6.png"),
    ]

    for path in outputs:
        assert path.exists()
        assert path.stat().st_size > 0
