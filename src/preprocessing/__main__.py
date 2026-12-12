"""Sinh dữ liệu đã tiền xử lý từ file gold.

Chạy từ gốc repo:  python -m src.preprocessing
Đọc   data/processed/gold_{train,val,test}.csv
Ghi   data/processed/preprocessed/preprocessed_{train,val,test}.csv  (gold + cột text_norm)
"""
from src.common.config import get_path
from src.common.console import setup_console
from src.preprocessing.text_cleaner import write_preprocessed_splits


def main() -> None:
    setup_console()
    processed_dir = get_path("processed_dir")
    for path in write_preprocessed_splits(processed_dir, processed_dir / "preprocessed"):
        print(f"Đã ghi {path}")


if __name__ == "__main__":
    main()
