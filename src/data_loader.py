"""Module đọc và kiểm tra dữ liệu đầu vào cho bộ dữ liệu Online Retail."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".xlsx", ".xls", ".csv")


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str] = REQUIRED_COLUMNS,
) -> None:
    """Kiểm tra DataFrame có chứa đầy đủ các cột bắt buộc hay không.

    Raises:
        ValueError: Nếu thiếu bất kỳ cột bắt buộc nào.
    """
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dữ liệu thiếu các cột bắt buộc: {', '.join(missing)}. "
            f"Các cột hiện có: {', '.join(map(str, df.columns))}"
        )


def load_online_retail_data(
    file_path: str | Path,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
    sheet_name: int | str = 0,
) -> pd.DataFrame:
    """Đọc bộ dữ liệu Online Retail từ file Excel hoặc CSV mà không làm thay đổi file gốc.

    Args:
        file_path: Đường dẫn tới file dữ liệu (.xlsx, .xls, hoặc .csv).
        required_columns: Danh sách các cột bắt buộc phải có trong dữ liệu.
        sheet_name: Tên hoặc chỉ số sheet khi đọc file Excel.

    Returns:
        Bản sao DataFrame chứa dữ liệu đã đọc.

    Raises:
        FileNotFoundError: Nếu file không tồn tại.
        ValueError: Nếu định dạng file không được hỗ trợ, file lỗi, rỗng,
            hoặc thiếu cột bắt buộc.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Định dạng file '{suffix}' không được hỗ trợ. "
            f"Chỉ hỗ trợ: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    try:
        if suffix in (".xlsx", ".xls"):
            df = pd.read_excel(
                path,
                sheet_name=sheet_name,
                dtype={"InvoiceNo": str, "StockCode": str},
            )
        else:
            df = pd.read_csv(
                path,
                dtype={"InvoiceNo": str, "StockCode": str},
            )
    except Exception as exc:
        raise ValueError(f"Không thể đọc file dữ liệu '{path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"File dữ liệu '{path}' không chứa bản ghi nào.")

    validate_required_columns(df, list(required_columns))
    return df.copy()
