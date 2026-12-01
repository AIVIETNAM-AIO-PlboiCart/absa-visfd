"""Chuẩn hóa văn bản tối thiểu cho TF-IDF (không phụ thuộc module tiền xử lý của A).

Dùng làm cấu hình "không dùng tiền xử lý của A". Khi src/preprocessing có code,
cấu hình mới sẽ gọi module đó thay vì hàm này.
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


NORMALIZERS = {"none": identity, "basic": basic_normalize}
