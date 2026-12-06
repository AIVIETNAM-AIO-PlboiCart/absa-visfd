"""Test luật của baseline rule-based, dùng câu tự viết (không chép từ dataset)."""
import pytest

from src.common.labels import ASPECTS
from src.rule_based.model import RuleBasedABSA


@pytest.fixture(scope="module")
def model():
    return RuleBasedABSA()


def found(model, text):
    return {a: v for a, v in model.predict_one(text).items() if v != "none"}


def test_tach_menh_de_khen_che(model):
    assert found(model, "Màn hình đẹp nhưng camera tệ") == {"SCREEN": "positive", "CAMERA": "negative"}


@pytest.mark.parametrize("text, expected", [
    ("camera không đẹp", {"CAMERA": "negative"}),
    ("chơi game không bị lag", {"PERFORMANCE": "positive"}),
    ("loa ko to", {"FEATURES": "negative"}),          # teencode được chuẩn hóa trước
    ("loa không chỉ to", {"FEATURES": "positive"}),   # "không chỉ" không phải phủ định
])
def test_phu_dinh(model, text, expected):
    assert found(model, text) == expected


def test_cum_dai_uu_tien(model):
    # "dung lượng pin" là pin, không phải bộ nhớ; "đánh giá" không phải giá
    assert set(found(model, "dung lượng pin ổn")) == {"BATTERY"}
    assert "PRICE" not in found(model, "đánh giá tốt")


def test_tu_cam_xuc_theo_khia_canh(model):
    assert found(model, "giá cao") == {"PRICE": "negative"}
    assert found(model, "cấu hình cao") == {"PERFORMANCE": "positive"}


def test_fallback_va_implicit(model):
    assert found(model, "rất mượt") == {"PERFORMANCE": "positive"}
    assert found(model, "cảm ứng mượt") == {"FEATURES": "positive"}
    assert found(model, "nóng máy") == {"PERFORMANCE": "negative"}


def test_nhac_khong_co_cam_xuc_dung_nhan_mac_dinh(model):
    assert found(model, "giá 5 triệu") == {"PRICE": "neutral"}


def test_khong_neu_khia_canh_la_general(model):
    assert found(model, "tuyệt vời") == {"GENERAL": "positive"}


def test_rong_va_format(model):
    pred = model.predict(["", "pin trâu"])
    assert list(pred.columns) == ASPECTS
    assert (pred.iloc[0] == "none").all()
    assert pred.loc[1, "BATTERY"] == "positive"


def test_tu_khen_chung_khong_gan_cho_gia(model):
    # "tốt trong tầm giá" khen máy; giá chỉ được nhắc tới (trung tính)
    assert found(model, "tốt trong tầm giá") == {"GENERAL": "positive", "PRICE": "neutral"}


def test_predict_text_cho_demo():
    from src.rule_based import predict_text

    out = predict_text("Màn hình đẹp nhưng pin tụt nhanh")
    assert list(out) == ASPECTS
    assert out["SCREEN"] == "positive" and out["BATTERY"] == "negative"
