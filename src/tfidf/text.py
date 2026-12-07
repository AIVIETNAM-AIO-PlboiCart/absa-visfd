"""Chọn cách tiền xử lý text cho TF-IDF, theo khóa `normalize:` trong configs.yaml.

none: text gốc ("không tiền xử lý").
prep: tiền xử lý chung (src/preprocessing) — dùng cho cấu hình chính thức combo_prep.
"""
from __future__ import annotations

from src.preprocessing.text_cleaner import preprocess_text


def identity(text: str) -> str:
    return str(text)


def preprocess(text: str) -> str:
    """Tiền xử lý chung (src/preprocessing): teencode, dấu thanh, ký tự lặp. Không tách từ.

    Giữ hàm bọc (thay vì dùng thẳng preprocess_text) để model .joblib đã lưu vẫn load được.
    """
    return preprocess_text(str(text))


NORMALIZERS = {"none": identity, "prep": preprocess}
