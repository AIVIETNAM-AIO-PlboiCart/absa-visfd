"""Chuyển câu trả lời của LLM về 10 nhãn theo format chung.

LLM đôi khi trả kèm ```json, thêm chữ giải thích, viết hoa/thường lẫn lộn hoặc dùng tiếng Việt
("tích cực"). Hàm ở đây cố gắng đọc được các trường hợp đó; phần không đọc được thì ghi "none"
và báo lỗi để đếm.
"""
from __future__ import annotations

import json
import re
import unicodedata

from src.common.labels import ASPECT_VI, ASPECTS, NONE, VALID_VALUES

_VALUE_ALIASES = {
    "positive": "positive", "pos": "positive", "tích cực": "positive", "tich cuc": "positive",
    "negative": "negative", "neg": "negative", "tiêu cực": "negative", "tieu cuc": "negative",
    "neutral": "neutral", "neu": "neutral", "trung tính": "neutral", "trung tinh": "neutral",
    "none": NONE, "null": NONE, "": NONE, "n/a": NONE, "không": NONE, "khong": NONE,
    "không đề cập": NONE, "not mentioned": NONE,
}


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).strip().lower()


# Khóa chấp nhận: tên tiếng Anh (không phân biệt hoa thường) hoặc tên tiếng Việt trong ASPECT_VI
_KEY_ALIASES = {_norm(a): a for a in ASPECTS}
_KEY_ALIASES.update({_norm(vi): a for a, vi in ASPECT_VI.items()})
_KEY_ALIASES.update({"ser_acc": "SER&ACC", "ser&acc": "SER&ACC", "service": "SER&ACC"})


class ParseError(ValueError):
    """Câu trả lời không phải JSON hợp lệ hoặc thiếu/sai khóa."""


def _extract_json(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)  # lấy khối {...} đầu tiên đến cuối
        if not m:
            raise ParseError("không tìm thấy JSON trong câu trả lời") from None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise ParseError(f"JSON lỗi: {e}") from None
    if not isinstance(obj, dict):
        raise ParseError("JSON không phải object")
    return obj


def parse_response(raw: str) -> tuple[dict[str, str], list[str]]:
    """Trả (nhãn cho 10 khía cạnh, danh sách cảnh báo). Không bao giờ raise.

    Khía cạnh thiếu hoặc giá trị lạ -> "none" và ghi cảnh báo.
    """
    labels = {a: NONE for a in ASPECTS}
    try:
        obj = _extract_json(raw or "")
    except ParseError as e:
        return labels, [str(e)]

    warnings: list[str] = []
    seen = set()
    for key, value in obj.items():
        aspect = _KEY_ALIASES.get(_norm(key))
        if aspect is None:
            warnings.append(f"khóa lạ: {key!r}")
            continue
        label = _VALUE_ALIASES.get(_norm(value) if value is not None else "")
        if label is None or label not in VALID_VALUES:
            warnings.append(f"{aspect}: giá trị lạ {value!r}")
            continue
        labels[aspect] = label
        seen.add(aspect)
    missing = [a for a in ASPECTS if a not in seen]
    if missing and len(missing) < len(ASPECTS):
        warnings.append(f"thiếu khóa: {missing}")
    elif not seen:
        warnings.append("không đọc được khóa nào")
    return labels, warnings
