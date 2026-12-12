"""Baseline rule-based. Cách dùng nhanh cho API/demo:

    from src.rule_based import predict_text
    predict_text("Màn hình đẹp nhưng pin tụt nhanh")
    # -> {'SCREEN': 'positive', 'CAMERA': 'none', ..., 'BATTERY': 'negative', ...}

Chấm điểm nhiều bình luận: RuleBasedABSA().predict(danh_sach_text) -> DataFrame 10 cột khía cạnh.
"""
from functools import lru_cache

from .model import RuleBasedABSA

__all__ = ["RuleBasedABSA", "get_model", "predict_text"]


@lru_cache(maxsize=1)
def get_model() -> RuleBasedABSA:
    """Dựng model một lần (đọc lexicon.yaml), các lần gọi sau dùng lại."""
    return RuleBasedABSA()


def predict_text(text: str) -> dict[str, str]:
    """Một bình luận THÔ (chưa tiền xử lý) -> {khía cạnh: positive/negative/neutral/none}, đủ 10 khía cạnh."""
    return get_model().predict_one(text)
