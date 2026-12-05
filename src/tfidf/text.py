"""Chuẩn hóa văn bản tối thiểu cho TF-IDF (không phụ thuộc module tiền xử lý của A).

basic: cấu hình "không dùng tiền xử lý của A" (B tự viết).
a:     gọi preprocess_text của A (src/preprocessing), dùng cho đợt thử nghiệm 2b.
"""
from __future__ import annotations

import re
import unicodedata

_REPEAT = re.compile(r"(\w)\1{2,}")          # "ngonnnn" -> "ngonn"
_NON_WORD = re.compile(r"[^\w\s]")           # bỏ dấu câu, emoji, ký hiệu
_SPACES = re.compile(r"\s+")


def basic_normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _REPEAT.sub(r"\1\1", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def identity(text: str) -> str:
    return str(text)


def a_preprocess(text: str) -> str:
    """Tiền xử lý của A (src/preprocessing): teencode, dấu thanh, ký tự lặp. Không tách từ.

    Import trễ để các cấu hình khác vẫn chạy được khi module của A chưa merge.
    """
    try:
        from src.preprocessing.text_cleaner import preprocess_text
    except ImportError as e:  # PR tiền xử lý của A chưa merge
        raise ImportError("normalize: a cần src/preprocessing/text_cleaner.py (PR của A)") from e
    return preprocess_text(str(text))


NORMALIZERS = {"none": identity, "basic": basic_normalize, "a": a_preprocess}
