"""Module trực quan hóa kết quả phân tích dữ liệu và luật kết hợp (Matplotlib & Seaborn)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["figure.facecolor"] = "white"


def _truncate_label(text: str, max_len: int = 48) -> str:
    text = str(text)
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _save_empty_figure(title: str, message: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=12,
        color="#555555",
        wrap=True,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_top_products(
    top_products_df: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 15,
) -> Path:
    """Biểu đồ 1: Top sản phẩm được mua nhiều nhất (theo số hóa đơn xuất hiện)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if top_products_df.empty:
        return _save_empty_figure(
            "Top sản phẩm được mua nhiều nhất",
            "Không có dữ liệu sản phẩm để hiển thị.",
            out,
        )

    data = top_products_df.head(top_n).copy()
    label_col = "Description" if "Description" in data.columns else "StockCode"
    data["Label"] = data.apply(
        lambda r: _truncate_label(f"{r[label_col]} ({r['StockCode']})", 46)
        if "StockCode" in data.columns and label_col != "StockCode"
        else _truncate_label(str(r[label_col]), 46),
        axis=1,
    )
    data = data.sort_values("So_hoa_don", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    y_pos = list(range(len(data)))
    bars = ax.barh(y_pos, data["So_hoa_don"], color=sns.color_palette("viridis", len(data)))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(data["Label"])

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max(data["So_hoa_don"].max() * 0.01, 1),
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,}",
            va="center",
            fontsize=9,
        )

    ax.set_title(f"Top {len(data)} sản phẩm được mua nhiều nhất", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Số lượng hóa đơn xuất hiện (hóa đơn)", fontsize=11)
    ax.set_ylabel("Sản phẩm", fontsize=11)
    ax.set_xlim(0, data["So_hoa_don"].max() * 1.13)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_transactions_over_time(
    monthly_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Biểu đồ 2: Phân bố số lượng giao dịch và doanh thu theo thời gian (tháng)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if monthly_df.empty:
        return _save_empty_figure(
            "Phân bố giao dịch theo thời gian",
            "Không có dữ liệu giao dịch theo thời gian để hiển thị.",
            out,
        )

    data = monthly_df.copy()
    fig, ax1 = plt.subplots(figsize=(11, 5.5))

    x_pos = range(len(data))
    bars = ax1.bar(
        x_pos,
        data["So_hoa_don"],
        color="#4C78A8",
        alpha=0.82,
        label="Số hóa đơn",
    )
    ax1.set_xticks(list(x_pos))
    ax1.set_xticklabels(data["Ky_thoi_gian"], rotation=45, ha="right")
    ax1.set_xlabel("Thời gian (Năm-Tháng)", fontsize=11)
    ax1.set_ylabel("Số lượng hóa đơn (hóa đơn)", fontsize=11, color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")

    for bar in bars:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#2c4a6b",
        )

    if "Tong_doanh_thu" in data.columns:
        ax2 = ax1.twinx()
        ax2.plot(
            list(x_pos),
            data["Tong_doanh_thu"] / 1000.0,
            color="#E45756",
            marker="o",
            linewidth=2.2,
            label="Doanh thu (nghìn GBP)",
        )
        ax2.set_ylabel("Doanh thu (nghìn GBP)", fontsize=11, color="#E45756")
        ax2.tick_params(axis="y", labelcolor="#E45756")
        ax2.grid(False)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    else:
        ax1.legend(loc="upper left")

    ax1.set_title("Phân bố giao dịch và doanh thu theo tháng", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_top_frequent_itemsets(
    itemsets_df: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 15,
    min_length: int = 2,
) -> Path:
    """Biểu đồ 3: Top tập sản phẩm phổ biến (ưu tiên tập có từ 2 sản phẩm trở lên)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if itemsets_df.empty:
        return _save_empty_figure(
            "Top tập sản phẩm phổ biến",
            "Không tìm thấy tập sản phẩm phổ biến nào để hiển thị.",
            out,
        )

    subset = itemsets_df[itemsets_df["length"] >= min_length].copy()
    title_suffix = f"(độ dài >= {min_length})"
    if subset.empty:
        subset = itemsets_df.copy()
        title_suffix = "(tất cả độ dài)"

    data = subset.sort_values("support", ascending=False).head(top_n).copy()
    label_col = "itemset_desc" if "itemset_desc" in data.columns else "itemset_str"
    data["Label"] = data[label_col].apply(lambda s: _truncate_label(s, 54))
    data = data.sort_values("support", ascending=True)

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    y_pos = list(range(len(data)))
    bars = ax.barh(
        y_pos,
        data["support"] * 100.0,
        color=sns.color_palette("mako", len(data)),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(data["Label"])

    max_val = (data["support"] * 100.0).max()
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.2f}%",
            va="center",
            fontsize=9,
        )

    ax.set_title(
        f"Top {len(data)} tập sản phẩm phổ biến {title_suffix}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Support (%)", fontsize=11)
    ax.set_ylabel("Tập sản phẩm", fontsize=11)
    ax.set_xlim(0, max_val * 1.15)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_itemsets_by_min_support(
    support_exp_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Biểu đồ 4: Số lượng tập phổ biến theo các ngưỡng min_support."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if support_exp_df.empty:
        return _save_empty_figure(
            "Số lượng tập phổ biến theo min_support",
            "Không có dữ liệu thử nghiệm ngưỡng min_support.",
            out,
        )

    data = support_exp_df.sort_values("min_support").copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    ax.plot(
        data["min_support"] * 100.0,
        data["num_itemsets"],
        marker="o",
        linewidth=2.3,
        color="#2A9D8F",
        label="Tổng số tập phổ biến",
    )
    if "num_len_2" in data.columns:
        ax.plot(
            data["min_support"] * 100.0,
            data["num_len_2"],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            color="#E76F51",
            label="Tập độ dài 2",
        )

    for _, row in data.iterrows():
        ax.annotate(
            f"{int(row['num_itemsets']):,}",
            (row["min_support"] * 100.0, row["num_itemsets"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )

    ax.set_title(
        "Ảnh hưởng của ngưỡng min_support đến số lượng tập phổ biến",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Ngưỡng min_support (%)", fontsize=11)
    ax.set_ylabel("Số lượng tập phổ biến", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_support_confidence_lift(
    rules_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Biểu đồ 5: Scatter plot giữa Support và Confidence, mã hóa Lift bằng màu sắc."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if rules_df.empty:
        return _save_empty_figure(
            "Phân bố Support - Confidence - Lift của các luật kết hợp",
            "Không có luật kết hợp nào thỏa mãn ngưỡng hiện tại.",
            out,
        )

    fig, ax = plt.subplots(figsize=(9.5, 6))
    scatter = ax.scatter(
        rules_df["support"] * 100.0,
        rules_df["confidence"] * 100.0,
        c=rules_df["lift"],
        cmap="plasma",
        s=75,
        alpha=0.82,
        edgecolors="#333333",
        linewidths=0.4,
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Lift", fontsize=11)

    ax.set_title(
        "Quan hệ giữa Support, Confidence và Lift của các luật kết hợp",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Support (%)", fontsize=11)
    ax.set_ylabel("Confidence (%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_top_association_rules(
    rules_df: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 15,
) -> Path:
    """Biểu đồ 6: Các luật kết hợp nổi bật nhất theo chỉ số Lift."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if rules_df.empty:
        return _save_empty_figure(
            "Các luật kết hợp nổi bật",
            "Không có luật kết hợp nào để hiển thị.",
            out,
        )

    data = rules_df.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    ).head(top_n).copy()

    label_col = "rule_desc" if "rule_desc" in data.columns else "rule_str"
    if "rule_str" in data.columns and label_col != "rule_str":
        data["Label"] = data.apply(
            lambda r: f"[{r['rule_str']}] {_truncate_label(r[label_col], 44)}",
            axis=1,
        )
    else:
        data["Label"] = data[label_col].apply(lambda s: _truncate_label(s, 58))
    data = data.sort_values("lift", ascending=True)

    fig, ax = plt.subplots(figsize=(13, max(4.5, 0.48 * len(data) + 1.8)))
    y_pos = list(range(len(data)))
    bars = ax.barh(
        y_pos,
        data["lift"],
        color=sns.color_palette("rocket_r", len(data)),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(data["Label"])

    max_lift = float(data["lift"].max())
    for bar, (_, row) in zip(bars, data.iterrows()):
        width = bar.get_width()
        ax.text(
            width + max_lift * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"Lift={row['lift']:.2f} | Conf={row['confidence']*100:.1f}% | Sup={row['support']*100:.2f}%",
            va="center",
            fontsize=8.5,
        )

    ax.axvline(1.0, color="#666666", linestyle="--", linewidth=1.2, label="Ngưỡng độc lập (Lift = 1)")
    ax.set_title(
        f"Top {len(data)} luật kết hợp nổi bật theo chỉ số Lift",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Lift", fontsize=11)
    ax.set_ylabel("Luật kết hợp (Antecedent -> Consequent)", fontsize=11)
    ax.set_xlim(0, max_lift * 1.38)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
