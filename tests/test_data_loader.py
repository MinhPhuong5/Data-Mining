"""Unit tests cho module src.data_loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import REQUIRED_COLUMNS, load_online_retail_data, validate_required_columns


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "InvoiceNo": ["536365", "536365"],
            "StockCode": ["85123A", "71053"],
            "Description": ["WHITE HANGING HEART T-LIGHT HOLDER", "WHITE METAL LANTERN"],
            "Quantity": [6, 6],
            "InvoiceDate": ["2010-12-01 08:26:00", "2010-12-01 08:26:00"],
            "UnitPrice": [2.55, 3.39],
            "CustomerID": [17850.0, 17850.0],
            "Country": ["United Kingdom", "United Kingdom"],
        }
    )


def test_load_valid_excel_file_and_preserve_original(tmp_path: Path) -> None:
    excel_path = tmp_path / "sample.xlsx"
    sample_df = _make_sample_df()
    sample_df.to_excel(excel_path, index=False)
    original_bytes = excel_path.read_bytes()

    loaded = load_online_retail_data(excel_path)

    assert len(loaded) == 2
    assert list(loaded.columns) == list(REQUIRED_COLUMNS)
    # Thay đổi trên DataFrame trả về không được làm thay đổi file gốc
    loaded.loc[0, "Quantity"] = 999
    assert excel_path.read_bytes() == original_bytes


def test_load_valid_csv_file(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    _make_sample_df().to_csv(csv_path, index=False)

    loaded = load_online_retail_data(csv_path)
    assert loaded.shape == (2, len(REQUIRED_COLUMNS))


def test_load_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.xlsx"
    with pytest.raises(FileNotFoundError):
        load_online_retail_data(missing_path)


def test_load_unsupported_extension_raises_value_error(tmp_path: Path) -> None:
    txt_path = tmp_path / "data.txt"
    txt_path.write_text("invalid content", encoding="utf-8")
    with pytest.raises(ValueError, match="không được hỗ trợ"):
        load_online_retail_data(txt_path)


def test_load_corrupted_excel_raises_value_error(tmp_path: Path) -> None:
    bad_excel = tmp_path / "corrupted.xlsx"
    bad_excel.write_bytes(b"not a real excel file")
    with pytest.raises(ValueError, match="Không thể đọc file"):
        load_online_retail_data(bad_excel)


def test_load_missing_required_columns_raises_value_error(tmp_path: Path) -> None:
    incomplete_csv = tmp_path / "incomplete.csv"
    df = _make_sample_df().drop(columns=["UnitPrice", "Country"])
    df.to_csv(incomplete_csv, index=False)

    with pytest.raises(ValueError, match="thiếu các cột bắt buộc"):
        load_online_retail_data(incomplete_csv)


def test_validate_required_columns_passes_on_valid_df() -> None:
    validate_required_columns(_make_sample_df())
