"""Module khám phá và thống kê dữ liệu giao dịch Online Retail."""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_basic_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Tính các chỉ số tổng quan cơ bản của bộ dữ liệu."""
    invoice_series = df["InvoiceNo"].astype(str).str.strip()
    cancelled_mask = invoice_series.str.upper().str.startswith("C")

    num_rows, num_cols = df.shape
    num_duplicates = int(df.duplicated().sum())
    num_invoices = int(invoice_series.nunique(dropna=True))
    num_cancelled_invoices = int(invoice_series[cancelled_mask].nunique(dropna=True))
    num_stock_codes = int(df["StockCode"].astype(str).str.strip().nunique(dropna=True))
    num_descriptions = int(df["Description"].dropna().astype(str).str.strip().nunique())
    num_customers = int(df["CustomerID"].nunique(dropna=True))
    num_countries = int(df["Country"].dropna().astype(str).str.strip().nunique())

    date_col = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    min_date = date_col.min()
    max_date = date_col.max()

    qty = pd.to_numeric(df["Quantity"], errors="coerce")
    price = pd.to_numeric(df["UnitPrice"], errors="coerce")

    rows = [
        ("Số dòng dữ liệu", num_rows),
        ("Số thuộc tính (cột)", num_cols),
        ("Số dòng trùng lặp hoàn toàn", num_duplicates),
        ("Tỷ lệ dòng trùng lặp (%)", round(num_duplicates / num_rows * 100, 4) if num_rows else 0.0),
        ("Số hóa đơn duy nhất (InvoiceNo)", num_invoices),
        ("Số hóa đơn bị hủy (bắt đầu bằng 'C')", num_cancelled_invoices),
        ("Số mã sản phẩm duy nhất (StockCode)", num_stock_codes),
        ("Số mô tả sản phẩm duy nhất (Description)", num_descriptions),
        ("Số khách hàng duy nhất (CustomerID)", num_customers),
        ("Số quốc gia (Country)", num_countries),
        ("Số bản ghi có Quantity <= 0", int((qty <= 0).sum())),
        ("Số bản ghi có UnitPrice <= 0", int((price <= 0).sum())),
        ("Thời điểm giao dịch sớm nhất", str(min_date) if pd.notna(min_date) else "N/A"),
        ("Thời điểm giao dịch muộn nhất", str(max_date) if pd.notna(max_date) else "N/A"),
    ]
    return pd.DataFrame(rows, columns=["Chi_so", "Gia_tri"])


def compute_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Thống kê kiểu dữ liệu và giá trị thiếu theo từng thuộc tính."""
    total = len(df)
    missing_count = df.isna().sum()
    summary = pd.DataFrame(
        {
            "Thuoc_tinh": df.columns,
            "Kieu_du_lieu": [str(dtype) for dtype in df.dtypes],
            "So_gia_tri_thieu": missing_count.values,
            "Ty_le_thieu_pct": (
                (missing_count.values / total * 100).round(4) if total > 0 else 0.0
            ),
            "So_gia_tri_duy_nhat": [int(df[col].nunique(dropna=True)) for col in df.columns],
        }
    )
    return summary.sort_values("So_gia_tri_thieu", ascending=False).reset_index(drop=True)


def analyze_top_products(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Phân tích các sản phẩm được mua nhiều nhất theo tần suất hóa đơn và tổng số lượng."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "StockCode",
                "Description",
                "So_hoa_don",
                "Tong_so_luong",
                "Tong_doanh_thu",
                "Ty_le_hoa_don_pct",
            ]
        )

    work = df.copy()
    work["StockCode"] = work["StockCode"].astype(str).str.strip()
    work["Description"] = work["Description"].fillna("").astype(str).str.strip()
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce").fillna(0)
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce").fillna(0)
    work["TotalPrice"] = work["Quantity"] * work["UnitPrice"]

    total_invoices = max(int(work["InvoiceNo"].nunique()), 1)

    desc_map = (
        work[work["Description"] != ""]
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else s.iloc[0])
    )

    agg = (
        work.groupby("StockCode", as_index=False)
        .agg(
            So_hoa_don=("InvoiceNo", "nunique"),
            Tong_so_luong=("Quantity", "sum"),
            Tong_doanh_thu=("TotalPrice", "sum"),
        )
    )
    agg["Description"] = agg["StockCode"].map(desc_map).fillna("Unknown")
    agg["Ty_le_hoa_don_pct"] = (agg["So_hoa_don"] / total_invoices * 100).round(4)
    agg["Tong_doanh_thu"] = agg["Tong_doanh_thu"].round(2)

    cols = [
        "StockCode",
        "Description",
        "So_hoa_don",
        "Tong_so_luong",
        "Tong_doanh_thu",
        "Ty_le_hoa_don_pct",
    ]
    return (
        agg[cols]
        .sort_values(["So_hoa_don", "Tong_so_luong"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def analyze_countries(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Phân tích giao dịch, khách hàng và doanh thu theo quốc gia."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Country",
                "So_hoa_don",
                "So_khach_hang",
                "Tong_so_luong",
                "Tong_doanh_thu",
                "Ty_le_hoa_don_pct",
            ]
        )

    work = df.copy()
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce").fillna(0)
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce").fillna(0)
    work["TotalPrice"] = work["Quantity"] * work["UnitPrice"]

    total_invoices = max(int(work["InvoiceNo"].nunique()), 1)

    agg = (
        work.groupby("Country", as_index=False)
        .agg(
            So_hoa_don=("InvoiceNo", "nunique"),
            So_khach_hang=("CustomerID", "nunique"),
            Tong_so_luong=("Quantity", "sum"),
            Tong_doanh_thu=("TotalPrice", "sum"),
        )
    )
    agg["Ty_le_hoa_don_pct"] = (agg["So_hoa_don"] / total_invoices * 100).round(4)
    agg["Tong_doanh_thu"] = agg["Tong_doanh_thu"].round(2)

    return (
        agg.sort_values("So_hoa_don", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def analyze_temporal_patterns(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Phân tích đặc điểm giao dịch theo tháng, thứ trong tuần và giờ trong ngày."""
    if df.empty:
        empty_cols = ["Ky_thoi_gian", "So_hoa_don", "Tong_so_luong", "Tong_doanh_thu"]
        return {
            "monthly": pd.DataFrame(columns=empty_cols),
            "day_of_week": pd.DataFrame(columns=["Thu_trong_tuan", "So_hoa_don", "Tong_doanh_thu"]),
            "hourly": pd.DataFrame(columns=["Gio", "So_hoa_don", "Tong_doanh_thu"]),
        }

    work = df.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work = work.dropna(subset=["InvoiceDate"])
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce").fillna(0)
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce").fillna(0)
    work["TotalPrice"] = work["Quantity"] * work["UnitPrice"]

    work["YearMonth"] = work["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = (
        work.groupby("YearMonth", as_index=False)
        .agg(
            So_hoa_don=("InvoiceNo", "nunique"),
            Tong_so_luong=("Quantity", "sum"),
            Tong_doanh_thu=("TotalPrice", "sum"),
        )
        .rename(columns={"YearMonth": "Ky_thoi_gian"})
        .sort_values("Ky_thoi_gian")
        .reset_index(drop=True)
    )
    monthly["Tong_doanh_thu"] = monthly["Tong_doanh_thu"].round(2)

    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    work["DayName"] = work["InvoiceDate"].dt.day_name()
    day_of_week = (
        work.groupby("DayName", as_index=False)
        .agg(
            So_hoa_don=("InvoiceNo", "nunique"),
            Tong_doanh_thu=("TotalPrice", "sum"),
        )
        .rename(columns={"DayName": "Thu_trong_tuan"})
    )
    day_of_week["Thu_trong_tuan"] = pd.Categorical(
        day_of_week["Thu_trong_tuan"], categories=day_order, ordered=True
    )
    day_of_week = day_of_week.sort_values("Thu_trong_tuan").reset_index(drop=True)
    day_of_week["Tong_doanh_thu"] = day_of_week["Tong_doanh_thu"].round(2)

    work["Hour"] = work["InvoiceDate"].dt.hour
    hourly = (
        work.groupby("Hour", as_index=False)
        .agg(
            So_hoa_don=("InvoiceNo", "nunique"),
            Tong_doanh_thu=("TotalPrice", "sum"),
        )
        .rename(columns={"Hour": "Gio"})
        .sort_values("Gio")
        .reset_index(drop=True)
    )
    hourly["Tong_doanh_thu"] = hourly["Tong_doanh_thu"].round(2)

    return {
        "monthly": monthly,
        "day_of_week": day_of_week,
        "hourly": hourly,
    }


def generate_eda_report(df: pd.DataFrame, top_n: int = 20) -> dict[str, Any]:
    """Tổng hợp đầy đủ các bảng thống kê khám phá dữ liệu."""
    temporal = analyze_temporal_patterns(df)
    return {
        "overview": compute_basic_overview(df),
        "missing_summary": compute_missing_summary(df),
        "top_products": analyze_top_products(df, top_n=top_n),
        "countries": analyze_countries(df, top_n=15),
        "monthly": temporal["monthly"],
        "day_of_week": temporal["day_of_week"],
        "hourly": temporal["hourly"],
    }
