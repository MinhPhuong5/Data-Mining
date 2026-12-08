# Phân tích Hành vi Mua hàng và Khai phá Luật Kết hợp trong Thương mại Điện tử (Online Retail)

Project Python thực nghiệm môn **Khai phá dữ liệu (Data Mining)** sử dụng bộ dữ liệu **Online Retail** từ UCI Machine Learning Repository và thuật toán **Apriori** (`mlxtend`) để tìm tập sản phẩm phổ biến và khai phá luật kết hợp.

## 1. Giới thiệu project

- **Nguồn dữ liệu:** [UCI Machine Learning Repository – Online Retail (ID: 352)](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Mục tiêu:**
  1. Khám phá đặc điểm dữ liệu giao dịch bán hàng (kích thước, giá trị thiếu, trùng lặp, khách hàng, quốc gia, thời gian, sản phẩm phổ biến).
  2. Tiền xử lý và làm sạch dữ liệu có ghi nhận nhật ký số dòng trước/sau từng bước.
  3. Chuyển đổi dữ liệu giao dịch sang ma trận nhị phân **Transaction / Basket**.
  4. Áp dụng thuật toán **Apriori** (`mlxtend`) tìm Frequent Itemsets và khai phá Association Rules.
  5. Đánh giá luật kết hợp qua **Support**, **Confidence**, **Lift**, trực quan hóa kết quả và kiểm thử tự động bằng `pytest`.

## 2. Cấu trúc thư mục

```text
online-retail-data-mining/
│
├── data/
│   ├── raw/
│   │   └── Online_Retail.xlsx
│   └── processed/
│       └── online_retail_cleaned.csv
│
├── notebooks/
│   └── Online_Retail_Analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── exploratory_analysis.py
│   ├── apriori_mining.py
│   └── visualization.py
│
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_apriori_mining.py
│   └── test_visualization.py
│
├── outputs/
│   ├── figures/
│   ├── frequent_itemsets/
│   └── association_rules/
│
├── main.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## 3. Cài đặt môi trường

Yêu cầu Python 3.10+ (đã kiểm thử trên Python 3.12).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Chuẩn bị dữ liệu

Đặt file `Online_Retail.xlsx` tải từ [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) vào đường dẫn:

```text
data/raw/Online_Retail.xlsx
```

## 5. Cách chạy chương trình chính

Chạy toàn bộ quy trình từ đọc dữ liệu, EDA, tiền xử lý, Apriori đến xuất CSV và biểu đồ PNG:

```powershell
.\.venv\Scripts\python main.py
```

Có thể tùy chỉnh tham số qua dòng lệnh:

```powershell
.\.venv\Scripts\python main.py --min-support 0.02 --max-len 3 --base-confidence 0.3 --filter-min-support 0.02 --filter-min-confidence 0.5 --filter-min-lift 1.5
```

## 6. Cách chạy Jupyter Notebook

Mở và chạy tương tác trong Jupyter:

```powershell
.\.venv\Scripts\python -m jupyter notebook notebooks/Online_Retail_Analysis.ipynb
```

Hoặc thực thi tự động toàn bộ Notebook từ đầu đến cuối bằng `nbconvert`:

```powershell
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/Online_Retail_Analysis.ipynb --ExecutePreprocessor.timeout=300
```

## 7. Cách chạy kiểm thử tự động

```powershell
.\.venv\Scripts\pytest
```

Bộ kiểm thử bao gồm 19 test case kiểm tra:
- `tests/test_data_loader.py`: Đọc Excel/CSV, xử lý thiếu file, sai định dạng, file lỗi, thiếu cột bắt buộc, bảo toàn dữ liệu gốc.
- `tests/test_preprocessing.py`: Làm sạch giá trị thiếu, hóa đơn hủy, số lượng âm, đơn giá `<= 0`, mã phí/dịch vụ, trùng lặp, chuyển đổi Basket và lấy mẫu theo hóa đơn.
- `tests/test_apriori_mining.py`: Đối chiếu Support, Confidence, Lift với dữ liệu tự tính bằng tay, kiểm tra tác động của `min_support` và lọc luật.
- `tests/test_visualization.py`: Sinh 6 biểu đồ PNG hợp lệ và xử lý an toàn khi dữ liệu rỗng hoặc ít luật.

## 8. Mô tả các kết quả đầu ra

### Dữ liệu đã làm sạch (`data/processed/`)
- `online_retail_cleaned.csv`: Toàn bộ bản ghi hợp lệ sau tiền xử lý (522,528 dòng, 19,773 hóa đơn, 3,793 mã sản phẩm).

### Thống kê & Khai phá CSV (`outputs/`)
- `outputs/data_statistics_raw.csv`: Thống kê tổng quan dữ liệu gốc.
- `outputs/missing_summary_raw.csv`: Thống kê kiểu dữ liệu và giá trị thiếu theo từng cột.
- `outputs/cleaning_log.csv`: Nhật ký số dòng trước/sau từng bước tiền xử lý.
- `outputs/data_statistics_cleaned.csv`: Thống kê tổng quan sau tiền xử lý.
- `outputs/popular_products.csv`: Top sản phẩm được mua nhiều nhất.
- `outputs/country_statistics.csv`: Thống kê giao dịch và doanh thu theo quốc gia.
- `outputs/monthly_transactions.csv`: Thống kê giao dịch và doanh thu theo tháng.
- `outputs/frequent_itemsets/min_support_experiment.csv`: So sánh số tập phổ biến theo các ngưỡng `min_support`.
- `outputs/frequent_itemsets/frequent_itemsets.csv`: Danh sách 395 tập phổ biến tìm được (`min_support=0.02`, `max_len=3`).
- `outputs/association_rules/confidence_experiment.csv`: Thử nghiệm các ngưỡng `min_confidence`.
- `outputs/association_rules/all_association_rules.csv`: Toàn bộ 169 luật kết hợp (`confidence >= 0.3`).
- `outputs/association_rules/filtered_association_rules.csv`: 61 luật kết hợp nổi bật sau lọc (`support >= 0.02`, `confidence >= 0.5`, `lift >= 1.5`).

### Biểu đồ trực quan PNG (`outputs/figures/`)
1. `01_top_products.png`: Top 15 sản phẩm được mua nhiều nhất.
2. `02_transactions_over_time.png`: Phân bố số lượng hóa đơn và doanh thu theo tháng.
3. `03_top_frequent_itemsets.png`: Top 15 tập sản phẩm phổ biến (độ dài >= 2).
4. `04_itemsets_by_min_support.png`: Ảnh hưởng của ngưỡng `min_support` đến số lượng tập phổ biến.
5. `05_support_confidence_lift.png`: Scatter plot giữa Support và Confidence (màu sắc biểu diễn Lift).
6. `06_top_association_rules.png`: Top 15 luật kết hợp nổi bật theo chỉ số Lift.
