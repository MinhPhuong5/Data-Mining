"""Chương trình chính thực thi toàn bộ quy trình khai phá luật kết hợp Online Retail."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.apriori_mining import (
    experiment_confidence_thresholds,
    experiment_min_support,
    filter_meaningful_rules,
    find_frequent_itemsets,
    mine_association_rules,
    prepare_itemsets_for_export,
    prepare_rules_for_export,
)
from src.data_loader import load_online_retail_data
from src.exploratory_analysis import generate_eda_report
from src.preprocessing import (
    build_product_lookup,
    create_basket_matrix,
    preprocess_online_retail,
    sample_by_invoice,
)
from src.visualization import (
    plot_itemsets_by_min_support,
    plot_support_confidence_lift,
    plot_top_association_rules,
    plot_top_frequent_itemsets,
    plot_top_products,
    plot_transactions_over_time,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Online_Retail.xlsx"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def run_pipeline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    min_support: float = 0.02,
    max_len: int | None = 3,
    base_confidence: float = 0.3,
    filter_min_support: float = 0.02,
    filter_min_confidence: float = 0.5,
    filter_min_lift: float = 1.5,
    sample_invoices: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Thực thi end-to-end từ đọc dữ liệu, tiền xử lý, Apriori đến xuất CSV và biểu đồ."""
    out_dir = Path(output_dir)
    proc_dir = Path(processed_dir)
    figures_dir = out_dir / "figures"
    itemsets_dir = out_dir / "frequent_itemsets"
    rules_dir = out_dir / "association_rules"

    for directory in (proc_dir, out_dir, figures_dir, itemsets_dir, rules_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Đọc dữ liệu từ: {data_path}")
    raw_df = load_online_retail_data(data_path)
    print(f"      Kích thước dữ liệu gốc: {raw_df.shape[0]:,} dòng x {raw_df.shape[1]} cột")

    print("[2/7] Khám phá dữ liệu gốc (EDA)...")
    raw_eda = generate_eda_report(raw_df, top_n=20)
    raw_eda["overview"].to_csv(out_dir / "data_statistics_raw.csv", index=False, encoding="utf-8-sig")
    raw_eda["missing_summary"].to_csv(
        out_dir / "missing_summary_raw.csv", index=False, encoding="utf-8-sig"
    )

    print("[3/7] Tiền xử lý và làm sạch dữ liệu...")
    cleaned_df, cleaning_log = preprocess_online_retail(
        raw_df,
        drop_missing_customer_id=False,
        remove_non_product_codes=True,
    )
    cleaned_df.to_csv(proc_dir / "online_retail_cleaned.csv", index=False, encoding="utf-8-sig")
    cleaning_log.to_csv(out_dir / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    print(
        f"      Sau tiền xử lý: {len(cleaned_df):,} dòng, "
        f"{cleaned_df['InvoiceNo'].nunique():,} hóa đơn hợp lệ, "
        f"{cleaned_df['StockCode'].nunique():,} mã sản phẩm"
    )

    print("[4/7] Thống kê dữ liệu sau tiền xử lý...")
    clean_eda = generate_eda_report(cleaned_df, top_n=20)
    clean_eda["overview"].to_csv(
        out_dir / "data_statistics_cleaned.csv", index=False, encoding="utf-8-sig"
    )
    clean_eda["top_products"].to_csv(
        out_dir / "popular_products.csv", index=False, encoding="utf-8-sig"
    )
    clean_eda["countries"].to_csv(
        out_dir / "country_statistics.csv", index=False, encoding="utf-8-sig"
    )
    clean_eda["monthly"].to_csv(
        out_dir / "monthly_transactions.csv", index=False, encoding="utf-8-sig"
    )

    # Tùy chọn lấy mẫu theo hóa đơn (mặc định None = dùng 100% dữ liệu hợp lệ)
    mining_df = cleaned_df
    sampling_info = None
    if sample_invoices is not None:
        mining_df, sampling_info = sample_by_invoice(
            cleaned_df, n_invoices=sample_invoices, random_state=random_state
        )
        print(
            f"      Lấy mẫu theo hóa đơn: {sampling_info['invoices_before']:,} -> "
            f"{sampling_info['invoices_after']:,} hóa đơn (random_state={random_state})"
        )

    print("[5/7] Chuyển đổi Transaction / Basket (ma trận nhị phân)...")
    product_lookup = build_product_lookup(mining_df)
    basket_df = create_basket_matrix(mining_df, invoice_col="InvoiceNo", item_col="StockCode")
    print(f"      Kích thước ma trận Basket: {basket_df.shape[0]:,} hóa đơn x {basket_df.shape[1]:,} sản phẩm")

    print("[6/7] Khai phá tập phổ biến & luật kết hợp bằng Apriori (Mlxtend)...")
    support_thresholds = [0.015, 0.02, 0.025, 0.03, 0.04, 0.05]
    support_exp_df = experiment_min_support(
        basket_df,
        support_thresholds=support_thresholds,
        max_len=max_len,
    )
    support_exp_df.to_csv(
        itemsets_dir / "min_support_experiment.csv", index=False, encoding="utf-8-sig"
    )

    frequent_itemsets = find_frequent_itemsets(
        basket_df,
        min_support=min_support,
        max_len=max_len,
        product_lookup=product_lookup,
    )
    prepare_itemsets_for_export(frequent_itemsets).to_csv(
        itemsets_dir / "frequent_itemsets.csv", index=False, encoding="utf-8-sig"
    )
    print(
        f"      Với min_support={min_support}, max_len={max_len}: "
        f"tìm thấy {len(frequent_itemsets):,} tập phổ biến"
    )

    confidence_thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    conf_exp_df = experiment_confidence_thresholds(
        frequent_itemsets, confidence_thresholds=confidence_thresholds
    )
    conf_exp_df.to_csv(
        rules_dir / "confidence_experiment.csv", index=False, encoding="utf-8-sig"
    )

    all_rules = mine_association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=base_confidence,
        product_lookup=product_lookup,
    )
    prepare_rules_for_export(all_rules).to_csv(
        rules_dir / "all_association_rules.csv", index=False, encoding="utf-8-sig"
    )

    filtered_rules = filter_meaningful_rules(
        all_rules,
        min_support=filter_min_support,
        min_confidence=filter_min_confidence,
        min_lift=filter_min_lift,
    )
    prepare_rules_for_export(filtered_rules).to_csv(
        rules_dir / "filtered_association_rules.csv", index=False, encoding="utf-8-sig"
    )
    print(
        f"      Luật kết hợp (confidence >= {base_confidence}): {len(all_rules):,} luật | "
        f"Luật sau lọc (sup >= {filter_min_support}, conf >= {filter_min_confidence}, lift >= {filter_min_lift}): "
        f"{len(filtered_rules):,} luật"
    )

    print("[7/7] Trực quan hóa và lưu biểu đồ PNG...")
    figure_paths = {
        "top_products": plot_top_products(
            clean_eda["top_products"], figures_dir / "01_top_products.png", top_n=15
        ),
        "transactions_over_time": plot_transactions_over_time(
            clean_eda["monthly"], figures_dir / "02_transactions_over_time.png"
        ),
        "top_frequent_itemsets": plot_top_frequent_itemsets(
            frequent_itemsets, figures_dir / "03_top_frequent_itemsets.png", top_n=15, min_length=2
        ),
        "itemsets_by_min_support": plot_itemsets_by_min_support(
            support_exp_df, figures_dir / "04_itemsets_by_min_support.png"
        ),
        "support_confidence_lift": plot_support_confidence_lift(
            all_rules, figures_dir / "05_support_confidence_lift.png"
        ),
        "top_association_rules": plot_top_association_rules(
            filtered_rules if not filtered_rules.empty else all_rules,
            figures_dir / "06_top_association_rules.png",
            top_n=15,
        ),
    }
    print(f"      Đã lưu {len(figure_paths)} biểu đồ vào: {figures_dir}")
    print("Hoàn tất toàn bộ quy trình khai phá dữ liệu!")

    return {
        "raw_shape": raw_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "basket_shape": basket_df.shape,
        "cleaning_log": cleaning_log,
        "support_experiment": support_exp_df,
        "confidence_experiment": conf_exp_df,
        "frequent_itemsets": frequent_itemsets,
        "all_rules": all_rules,
        "filtered_rules": filtered_rules,
        "figure_paths": figure_paths,
        "sampling_info": sampling_info,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phân tích hành vi mua hàng và khai phá luật kết hợp Online Retail (Apriori)."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--min-support", type=float, default=0.02)
    parser.add_argument("--max-len", type=int, default=3)
    parser.add_argument("--base-confidence", type=float, default=0.3)
    parser.add_argument("--filter-min-support", type=float, default=0.02)
    parser.add_argument("--filter-min-confidence", type=float, default=0.5)
    parser.add_argument("--filter-min-lift", type=float, default=1.5)
    parser.add_argument("--sample-invoices", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        processed_dir=args.processed_dir,
        min_support=args.min_support,
        max_len=args.max_len,
        base_confidence=args.base_confidence,
        filter_min_support=args.filter_min_support,
        filter_min_confidence=args.filter_min_confidence,
        filter_min_lift=args.filter_min_lift,
        sample_invoices=args.sample_invoices,
        random_state=args.random_state,
    )
