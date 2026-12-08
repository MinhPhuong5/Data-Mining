"""Unit tests cho module src.preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import (
    build_product_lookup,
    create_basket_matrix,
    preprocess_online_retail,
    sample_by_invoice,
)


def _make_dirty_retail_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "InvoiceNo": [
                "500001",  # Hợp lệ - sp A
                "500001",  # Trùng lặp hoàn toàn với dòng 0
                "500001",  # Hợp lệ - sp B (cùng hóa đơn 500001)
                "500001",  # Hợp lệ - sp A xuất hiện lần 2 với số lượng khác
                "C500002", # Hóa đơn bị hủy
                "500003",  # Quantity âm
                "500004",  # UnitPrice <= 0
                "500005",  # Thiếu Description
                "500006",  # Mã phí vận chuyển POST (không phải sản phẩm)
                "500007",  # Hợp lệ nhưng thiếu CustomerID (khách vãng lai)
            ],
            "StockCode": [
                "10001A",
                "10001A",
                "10002B",
                "10001A",
                "10001A",
                "10003C",
                "10004D",
                "10005E",
                "POST",
                "10002B",
            ],
            "Description": [
                "  ITEM A  ",
                "  ITEM A  ",
                "ITEM B",
                "ITEM A",
                "ITEM A",
                "ITEM C",
                "ITEM D",
                None,
                "POSTAGE",
                "ITEM B",
            ],
            "Quantity": [2, 2, 1, 3, -2, -5, 1, 1, 1, 4],
            "InvoiceDate": [
                "2011-01-10 10:00:00",
                "2011-01-10 10:00:00",
                "2011-01-10 10:00:00",
                "2011-01-10 10:00:00",
                "2011-01-10 10:05:00",
                "2011-01-10 10:10:00",
                "2011-01-10 10:15:00",
                "2011-01-10 10:20:00",
                "2011-01-10 10:25:00",
                "2011-01-10 10:30:00",
            ],
            "UnitPrice": [5.0, 5.0, 10.0, 5.0, 5.0, 3.0, 0.0, 2.0, 18.0, 10.0],
            "CustomerID": [12345.0, 12345.0, 12345.0, 12345.0, 12345.0, 12346.0, 12347.0, 12348.0, 12349.0, None],
            "Country": ["United Kingdom"] * 10,
        }
    )


def test_preprocess_online_retail_cleans_all_invalid_records() -> None:
    raw_df = _make_dirty_retail_df()
    raw_copy = raw_df.copy()

    cleaned_df, log_df = preprocess_online_retail(
        raw_df,
        drop_missing_customer_id=False,
        remove_non_product_codes=True,
    )

    # Không làm thay đổi DataFrame đầu vào
    pd.testing.assert_frame_equal(raw_df, raw_copy)

    # Chỉ giữ lại 4 dòng hợp lệ: 500001 (10001A qty=2), 500001 (10002B), 500001 (10001A qty=3), 500007 (10002B)
    assert len(cleaned_df) == 4
    assert set(cleaned_df["InvoiceNo"]) == {"500001", "500007"}
    assert "POST" not in set(cleaned_df["StockCode"])
    assert (cleaned_df["Quantity"] > 0).all()
    assert (cleaned_df["UnitPrice"] > 0).all()
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df["InvoiceDate"])
    assert "TotalPrice" in cleaned_df.columns
    assert cleaned_df.loc[cleaned_df["InvoiceNo"] == "500007", "TotalPrice"].iat[0] == 40.0

    # Kiểm tra log ghi nhận đầy đủ
    assert log_df.iloc[0]["So_dong_truoc"] == 10
    assert log_df.iloc[-1]["So_dong_sau"] == 4


def test_preprocess_can_optionally_drop_missing_customer_id() -> None:
    raw_df = _make_dirty_retail_df()
    cleaned_df, _ = preprocess_online_retail(raw_df, drop_missing_customer_id=True)
    assert set(cleaned_df["InvoiceNo"]) == {"500001"}
    assert cleaned_df["CustomerID"].isna().sum() == 0


def test_create_basket_matrix_preserves_invoice_grouping_and_binary_encoding() -> None:
    raw_df = _make_dirty_retail_df()
    cleaned_df, _ = preprocess_online_retail(raw_df)

    basket = create_basket_matrix(cleaned_df, invoice_col="InvoiceNo", item_col="StockCode")

    assert list(basket.index.sort_values()) == ["500001", "500007"]
    assert set(basket.columns) == {"10001A", "10002B"}

    # Hóa đơn 500001 có 10001A xuất hiện 2 dòng nhưng vẫn chỉ mã hóa là 1, và 10002B cùng giỏ hàng
    assert basket.loc["500001", "10001A"] == 1
    assert basket.loc["500001", "10002B"] == 1

    # Hóa đơn 500007 chỉ có 10002B
    assert basket.loc["500007", "10001A"] == 0
    assert basket.loc["500007", "10002B"] == 1

    # Toàn bộ giá trị chỉ gồm 0 hoặc 1
    assert set(basket.values.ravel().tolist()).issubset({0, 1})


def test_build_product_lookup_returns_clean_descriptions() -> None:
    raw_df = _make_dirty_retail_df()
    cleaned_df, _ = preprocess_online_retail(raw_df)
    lookup = build_product_lookup(cleaned_df)
    assert lookup["10001A"] == "ITEM A"
    assert lookup["10002B"] == "ITEM B"


def test_sample_by_invoice_keeps_baskets_intact_and_reproducible() -> None:
    df = pd.DataFrame(
        {
            "InvoiceNo": ["I1", "I1", "I2", "I2", "I3", "I3", "I4"],
            "StockCode": ["A", "B", "A", "C", "B", "D", "A"],
        }
    )
    sample1, info1 = sample_by_invoice(df, n_invoices=2, random_state=42)
    sample2, info2 = sample_by_invoice(df, n_invoices=2, random_state=42)

    pd.testing.assert_frame_equal(sample1, sample2)
    assert info1 == info2
    assert info1["invoices_before"] == 4
    assert info1["invoices_after"] == 2

    # Mỗi hóa đơn được chọn phải giữ nguyên toàn bộ sản phẩm của nó
    for inv in sample1["InvoiceNo"].unique():
        expected_items = set(df.loc[df["InvoiceNo"] == inv, "StockCode"])
        actual_items = set(sample1.loc[sample1["InvoiceNo"] == inv, "StockCode"])
        assert actual_items == expected_items
