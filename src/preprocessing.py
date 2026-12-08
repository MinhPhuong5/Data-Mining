"""Module tiền xử lý, làm sạch dữ liệu và chuyển đổi Transaction / Basket."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Các mã StockCode không đại diện cho sản phẩm bán lẻ thực sự
# (phí vận chuyển, điều chỉnh thủ công, phí ngân hàng, chiết khấu, mẫu thử, v.v.)
NON_PRODUCT_STOCK_CODES: frozenset[str] = frozenset(
    {
        "POST",
        "DOT",
        "M",
        "D",
        "S",
        "B",
        "C2",
        "CRUK",
        "AMAZONFEE",
        "BANK CHARGES",
        "PADS",
        "ADJUST",
        "ADJUST2",
        "DCGS0003",
        "DCGS0004",
        "DCGS0069",
        "DCGS0070",
        "DCGS0076",
        "GIFT_0001_10",
        "GIFT_0001_20",
        "GIFT_0001_30",
        "GIFT_0001_40",
        "GIFT_0001_50",
    }
)


def _append_log(
    log_entries: list[dict[str, Any]],
    step: str,
    reason: str,
    rows_before: int,
    rows_after: int,
) -> None:
    removed = rows_before - rows_after
    pct_removed = round((removed / rows_before) * 100, 4) if rows_before > 0 else 0.0
    log_entries.append(
        {
            "Buoc": step,
            "Ly_do": reason,
            "So_dong_truoc": rows_before,
            "So_dong_sau": rows_after,
            "So_dong_loai_bo": removed,
            "Ty_le_loai_bo_pct": pct_removed,
        }
    )


def preprocess_online_retail(
    df: pd.DataFrame,
    drop_missing_customer_id: bool = False,
    remove_non_product_codes: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tiền xử lý bộ dữ liệu Online Retail theo từng bước có ghi nhận số lượng bản ghi.

    Args:
        df: DataFrame thô ban đầu (không bị chỉnh sửa trực tiếp).
        drop_missing_customer_id: Có loại bỏ bản ghi thiếu CustomerID hay không.
            Mặc định False vì đơn vị khai phá luật kết hợp là hóa đơn (InvoiceNo),
            nên các giao dịch khách vãng lai hợp lệ vẫn mang thông tin giỏ hàng có giá trị.
        remove_non_product_codes: Có loại bỏ các mã phí/dịch vụ (POST, DOT, M, ...)
            không phải sản phẩm thương mại hay không.

    Returns:
        Tuple (cleaned_df, cleaning_log_df).
    """
    work = df.copy()
    log_entries: list[dict[str, Any]] = []

    initial_rows = len(work)
    _append_log(
        log_entries,
        step="0. Dữ liệu gốc ban đầu",
        reason="Ghi nhận số lượng bản ghi trước khi tiền xử lý",
        rows_before=initial_rows,
        rows_after=initial_rows,
    )

    # 1. Chuẩn hóa kiểu dữ liệu và khoảng trắng
    before = len(work)
    for col in ("InvoiceNo", "StockCode", "Description", "Country"):
        if col in work.columns:
            # Giữ nguyên giá trị NaN, chỉ chuẩn hóa chuỗi cho các giá trị không null
            mask_notna = work[col].notna()
            work.loc[mask_notna, col] = (
                work.loc[mask_notna, col].astype(str).str.strip()
            )
            # Chuỗi rỗng hoặc 'nan' sau khi strip coi là thiếu
            work.loc[
                work[col].isin(["", "nan", "NaN", "None", "NULL"]),
                col,
            ] = pd.NA

    work["StockCode"] = work["StockCode"].apply(
        lambda v: v.upper() if pd.notna(v) else v
    )
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce")
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce")
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work["CustomerID"] = pd.to_numeric(work["CustomerID"], errors="coerce").astype("Int64")

    _append_log(
        log_entries,
        step="1. Chuẩn hóa kiểu dữ liệu",
        reason="Chuyển đổi InvoiceDate sang datetime, Quantity/UnitPrice sang số, chuẩn hóa chuỗi ký tự",
        rows_before=before,
        rows_after=len(work),
    )

    # 2. Loại bỏ bản ghi trùng lặp hoàn toàn
    before = len(work)
    work = work.drop_duplicates()
    _append_log(
        log_entries,
        step="2. Loại bỏ bản ghi trùng lặp",
        reason="Tránh nhân bản dòng giao dịch làm sai lệch thống kê số lượng và doanh thu",
        rows_before=before,
        rows_after=len(work),
    )

    # 3. Xử lý giá trị thiếu ở các trường bắt buộc
    before = len(work)
    required_non_null = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "InvoiceDate",
    ]
    work = work.dropna(subset=required_non_null)
    _append_log(
        log_entries,
        step="3. Loại bỏ thiếu giá trị ở trường cốt lõi",
        reason="Không thể xác định hóa đơn, sản phẩm, số lượng, đơn giá hoặc thời gian hợp lệ",
        rows_before=before,
        rows_after=len(work),
    )

    # 4. Xử lý hóa đơn bị hủy (InvoiceNo bắt đầu bằng 'C')
    before = len(work)
    cancelled_mask = work["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    work = work[~cancelled_mask]
    _append_log(
        log_entries,
        step="4. Loại bỏ hóa đơn bị hủy (InvoiceNo bắt đầu bằng 'C')",
        reason="Hóa đơn hủy không phản ánh hành vi mua hàng thành công",
        rows_before=before,
        rows_after=len(work),
    )

    # 5. Xử lý số lượng âm hoặc bằng 0
    before = len(work)
    work = work[work["Quantity"] > 0]
    _append_log(
        log_entries,
        step="5. Loại bỏ Quantity <= 0",
        reason="Số lượng âm hoặc bằng 0 thường là hàng trả lại, kiểm kê hoặc lỗi nhập liệu",
        rows_before=before,
        rows_after=len(work),
    )

    # 6. Xử lý đơn giá không hợp lệ (UnitPrice <= 0)
    before = len(work)
    work = work[work["UnitPrice"] > 0]
    _append_log(
        log_entries,
        step="6. Loại bỏ UnitPrice <= 0",
        reason="Đơn giá âm hoặc bằng 0 là điều chỉnh nợ xấu, hàng tặng nội bộ hoặc lỗi giá",
        rows_before=before,
        rows_after=len(work),
    )

    # 7. Loại bỏ mã không phải sản phẩm (phí vận chuyển, phí ngân hàng, điều chỉnh thủ công...)
    if remove_non_product_codes:
        before = len(work)
        non_product_mask = work["StockCode"].isin(NON_PRODUCT_STOCK_CODES)
        work = work[~non_product_mask]
        _append_log(
            log_entries,
            step="7. Loại bỏ mã phí/dịch vụ không phải sản phẩm",
            reason="Loại các mã như POST, DOT, M, BANK CHARGES để tránh làm nhiễu luật kết hợp",
            rows_before=before,
            rows_after=len(work),
        )

    # 8. Tùy chọn loại bỏ thiếu CustomerID (mặc định giữ lại cho Market Basket Analysis)
    if drop_missing_customer_id:
        before = len(work)
        work = work.dropna(subset=["CustomerID"])
        _append_log(
            log_entries,
            step="8. Loại bỏ thiếu CustomerID",
            reason="Chỉ giữ các giao dịch định danh được khách hàng theo cấu hình yêu cầu",
            rows_before=before,
            rows_after=len(work),
        )

    # Thêm cột TotalPrice phục vụ phân tích doanh thu
    work["TotalPrice"] = (work["Quantity"] * work["UnitPrice"]).round(2)
    work = work.reset_index(drop=True)

    cleaning_log = pd.DataFrame(log_entries)
    return work, cleaning_log


def build_product_lookup(df: pd.DataFrame) -> dict[str, str]:
    """Tạo ánh xạ StockCode -> Description phổ biến nhất để giải thích luật kết hợp."""
    if df.empty:
        return {}

    valid = df.dropna(subset=["StockCode", "Description"]).copy()
    valid["StockCode"] = valid["StockCode"].astype(str).str.strip().str.upper()
    valid["Description"] = valid["Description"].astype(str).str.strip()
    valid = valid[valid["Description"] != ""]
    if valid.empty:
        return {}

    lookup = (
        valid.groupby("StockCode")["Description"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else s.iloc[0])
        .to_dict()
    )
    return lookup


def sample_by_invoice(
    df: pd.DataFrame,
    n_invoices: int | None = None,
    frac: float | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lấy mẫu theo hóa đơn (InvoiceNo) để bảo toàn nguyên vẹn cấu trúc giỏ hàng.

    Args:
        df: DataFrame sau tiền xử lý.
        n_invoices: Số lượng hóa đơn cần lấy mẫu.
        frac: Tỷ lệ hóa đơn cần lấy mẫu trong (0, 1].
        random_state: Hạt giống ngẫu nhiên đảm bảo tái lập.

    Returns:
        Tuple (sampled_df, sampling_info).
    """
    if (n_invoices is None) == (frac is None):
        raise ValueError("Phải chỉ định chính xác một trong hai tham số: n_invoices hoặc frac.")

    unique_invoices = pd.Series(df["InvoiceNo"].dropna().unique())
    total_invoices = len(unique_invoices)

    if total_invoices == 0:
        return df.copy(), {
            "invoices_before": 0,
            "invoices_after": 0,
            "rows_before": len(df),
            "rows_after": len(df),
            "random_state": random_state,
        }

    if n_invoices is not None:
        if n_invoices <= 0:
            raise ValueError("n_invoices phải lớn hơn 0.")
        sample_size = min(n_invoices, total_invoices)
        selected = unique_invoices.sample(n=sample_size, random_state=random_state)
    else:
        if frac is None or not (0 < frac <= 1):
            raise ValueError("frac phải nằm trong khoảng (0, 1].")
        selected = unique_invoices.sample(frac=frac, random_state=random_state)

    sampled_df = df[df["InvoiceNo"].isin(set(selected))].reset_index(drop=True)
    info = {
        "invoices_before": total_invoices,
        "invoices_after": int(sampled_df["InvoiceNo"].nunique()),
        "rows_before": len(df),
        "rows_after": len(sampled_df),
        "random_state": random_state,
    }
    return sampled_df, info


def create_basket_matrix(
    df: pd.DataFrame,
    invoice_col: str = "InvoiceNo",
    item_col: str = "StockCode",
    as_bool: bool = False,
) -> pd.DataFrame:
    """Chuyển đổi dữ liệu giao dịch sang ma trận nhị phân Transaction / Basket.

    Mỗi hàng là một hóa đơn (InvoiceNo), mỗi cột là một sản phẩm (item_col).
    Giá trị 1 (hoặc True) biểu thị sản phẩm xuất hiện trong hóa đơn; 0 (hoặc False) là không xuất hiện.
    Sản phẩm xuất hiện nhiều lần trong cùng hóa đơn vẫn chỉ tính là 1 lần xuất hiện.
    """
    if df.empty:
        return pd.DataFrame()

    if invoice_col not in df.columns or item_col not in df.columns:
        raise ValueError(
            f"Thiếu cột '{invoice_col}' hoặc '{item_col}' để tạo ma trận giỏ hàng."
        )

    pairs = df[[invoice_col, item_col]].dropna().drop_duplicates()
    if pairs.empty:
        return pd.DataFrame()

    pairs = pairs.assign(_present=1)
    basket = pairs.pivot(index=invoice_col, columns=item_col, values="_present").fillna(0)

    if as_bool:
        return basket.astype(bool)
    return basket.astype("uint8")
