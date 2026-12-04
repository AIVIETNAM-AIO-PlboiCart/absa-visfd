"""Test cho src/preprocessing/text_cleaner.py.

Mỗi ca trong CASES là một quy tắc chuẩn hóa đã kiểm tra trên dữ liệu train.
Thêm luật mới: thêm một dòng (đầu vào, đầu ra mong muốn) vào nhóm tương ứng.
"""
import pandas as pd
import pytest

from src.common.io import write_gold
from src.common.labels import ASPECTS, GOLD_COLUMNS, NONE
from src.preprocessing import (
    normalize_text,
    preprocess_dataframe,
    preprocess_text,
    segment_text,
    read_preprocessed,
    write_preprocessed_splits,
)
from src.common.io import FormatError

CASES = [
    # --- cơ bản: chữ thường, khoảng trắng, NFC, zero-width ---
    ("  Pin   TRÂU  ", "pin trâu"),
    ("pin​ trâu﻿", "pin trâu"),
    ("pin trâu", "pin trâu"),                         # dạng tổ hợp (NFD) -> NFC
    ("Máy đẹp 😍", "máy đẹp 😍"),                           # giữ emoji
    ("may dep", "may dep"),                                  # không tự thêm dấu
    # --- đồng nhất dấu thanh ở âm tiết mở oa/oe/uy: kiểu "hòa" ---
    ("hoà bình", "hòa bình"),
    ("Hoà", "hòa"),
    ("khoẻ", "khỏe"),
    ("thuỳ", "thùy"),
    ("xoá app", "xóa app"),
    ("quý khách", "quý khách"),                              # "qu" là phụ âm đầu: giữ nguyên
    ("hoạt động", "hoạt động"),                              # âm tiết đóng: giữ nguyên
    ("toàn bộ", "toàn bộ"),
    ("ủy ban", "ủy ban"),
    # --- rút gọn chữ kéo dài, dấu câu lặp ---
    ("đẹppppp quá!!!", "đẹp quá!"),
    ("okkkk", "ok"),
    ("koooo thích", "không thích"),                          # rút gọn chạy trước từ điển
    ("kkkkkk", "kkk"),                                       # tiếng cười, KHÔNG thành "không"
    ("sss20ultra", "sss20ultra"),                            # token có chữ số giữ nguyên
    ("chờ...", "chờ."),
    # --- từ điển: chỉ thay nguyên từ ---
    ("ko thích", "không thích"),
    ("k ổn", "không ổn"),
    ("mua dc 2 tuần", "mua được 2 tuần"),
    ("mn ơi", "mọi người ơi"),
    ("giá 5k", "giá 5k"),                                    # "k" trong "5k" giữ nguyên
    ("samsung a51", "samsung a51"),
    # --- luật ngữ cảnh: sd, tr ---
    ("sd được 1 năm", "sử dụng được 1 năm"),
    ("có khe thẻ sd", "có khe thẻ sd"),
    ("giá 8tr990", "giá 8 triệu 990"),
    ("giá 3 tr", "giá 3 triệu"),
    # --- chính tả: từ sai thường gặp (>= 8 lần trong train) ---
    ("bin trâu", "pin trâu"),
    ("sạc bin nhanh", "sạc pin nhanh"),
    ("xạc nhanh", "sạc nhanh"),
    ("mua sài được 1 tháng", "mua xài được 1 tháng"),
    ("sài gòn", "sài gòn"),                                  # địa danh giữ nguyên
    ("1 tháng rùi", "1 tháng rồi"),
    ("nhưg pin yếu", "nhưng pin yếu"),
    ("giá wá cao", "giá quá cao"),
    ("máy androi", "máy android"),
    ("nghe blutooth", "nghe bluetooth"),
    ("giá 9trieu", "giá 9 triệu"),
    ("tin nhắn", "tin nhắn"),                                # từ đúng giống từ sai: giữ nguyên
    ("mất nhiều thời gian", "mất nhiều thời gian"),
    ("xài được", "xài được"),
    # --- bt: "biết" sau phủ định / trước "là", còn lại "bình thường" ---
    ("ko bt dùng", "không biết dùng"),
    ("chưa bt", "chưa biết"),
    ("bt là", "biết là"),
    ("pin bt", "pin bình thường"),
    # --- kh: "khách hàng" theo ngữ cảnh, còn lại "không" ---
    ("phục vụ kh tốt", "phục vụ khách hàng tốt"),
    ("kh thích", "không thích"),
    # --- ch: chỉ đổi khi rõ là "chưa" ---
    ("ch biết", "chưa biết"),
    ("tải trên ch play", "tải trên ch play"),
    # --- thui ---
    ("vậy thui", "vậy thôi"),
    ("màn hình đen thui", "màn hình đen thui"),
    # --- đại từ một chữ cái ---
    ("m thấy ổn", "mình thấy ổn"),
    ("camera 4 m", "camera 4 m"),                            # megapixel
    ("t thích", "tôi thích"),
    # --- h ---
    ("bây h", "bây giờ"),
    ("mua h qua", "mua hôm qua"),
    ("sóng h+", "sóng h+"),
    ("chữ h", "chữ h"),
    # --- v ---
    ("như v mà cũng bán", "như vậy mà cũng bán"),
    ("sao v ạ???", "sao vậy ạ?"),
    ("tầm giá này v là ngon", "tầm giá này vậy là ngon"),
    ("gọi điện, nghe nhạc v.v", "gọi điện, nghe nhạc vân vân"),
    ("zalo v..v thì mượt", "zalo vân vân thì mượt"),              # "v..v" -> "v.v" -> vân vân
    ("thua cả f1 v mà 32 mp", "thua cả f1 vậy mà 32 mp"),
    ("mong đợi của tôi.v", "mong đợi của tôi.vậy"),
    ("zalo .v.v.v rất kém", "zalo .vân vân rất kém"),
    ("máy lạnh v.v... hoạt động tốt", "máy lạnh vân vân. hoạt động tốt"),
    ("lag quá :v", "lag quá :v"),                                  # emoticon giữ nguyên
    ("giật vãi chưởng:v còn lại ổn", "giật vãi chưởng:v còn lại ổn"),
    ("trong c.v", "trong c.v"),                                    # "công việc", giữ nguyên
    ("vivo v15", "vivo v15"),
]


@pytest.mark.parametrize("raw, expected", CASES)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


def test_preprocess_text_matches_normalize():
    s = "Máy ko bt dùng, pin trâu lắm, giá 8tr990"
    assert preprocess_text(s) == normalize_text(s)


def test_normalize_is_idempotent():
    """Chạy hai lần phải ra cùng kết quả (an toàn khi dữ liệu đã được chuẩn hóa)."""
    for raw, _ in CASES:
        once = normalize_text(raw)
        assert normalize_text(once) == once


def test_rejects_non_string():
    with pytest.raises(TypeError):
        normalize_text(None)


def test_no_collapse_repeats():
    assert normalize_text("đẹppppp!!!", collapse_repeats=False) == "đẹppppp!!!"


def test_custom_map_replaces_default_and_skips_context_rules():
    out = normalize_text("ko bt, sd tốt", teencode_map={"ko": "không"})
    assert out == "không bt, sd tốt"


def test_empty_custom_map():
    assert normalize_text("ko bt", teencode_map={}) == "ko bt"


def test_segment_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        segment_text("pin trâu")
    with pytest.raises(NotImplementedError):
        preprocess_text("pin trâu", segment=True)


def test_preprocess_dataframe_adds_column_without_mutating():
    df = pd.DataFrame({"id": ["train_00001", "train_00002"], "text": ["Ko thích", "Pin bt"]})
    original = df.copy()
    out = preprocess_dataframe(df)
    assert out["text_norm"].tolist() == ["không thích", "pin bình thường"]
    assert out["text"].tolist() == original["text"].tolist()   # giữ văn bản gốc
    assert df.equals(original)                                  # không sửa DataFrame đầu vào


def test_preprocess_dataframe_missing_column():
    with pytest.raises(KeyError):
        preprocess_dataframe(pd.DataFrame({"id": ["x"]}))


def test_write_preprocessed_splits(tmp_path):
    gold_dir, out_dir = tmp_path / "processed", tmp_path / "processed" / "preprocessed"
    for split in ("train", "val"):
        row = {"id": f"{split}_00001", "text": "Pin bt, ko thích", "n_star": "3",
               "has_others": "0", **{a: NONE for a in ASPECTS}}
        write_gold(pd.DataFrame([row], columns=GOLD_COLUMNS), gold_dir / f"gold_{split}.csv")
    gold_before = (gold_dir / "gold_train.csv").read_bytes()

    written = write_preprocessed_splits(gold_dir, out_dir, splits=("train", "val"))

    assert [p.name for p in written] == ["preprocessed_train.csv", "preprocessed_val.csv"]
    out = pd.read_csv(written[0], dtype=str, keep_default_na=False)
    assert list(out.columns) == GOLD_COLUMNS + ["text_norm"]
    assert out.loc[0, "text"] == "Pin bt, ko thích"                 # văn bản gốc giữ nguyên
    assert out.loc[0, "text_norm"] == "pin bình thường, không thích"
    assert (gold_dir / "gold_train.csv").read_bytes() == gold_before  # gold không bị sửa


def _write_one_split(tmp_path):
    gold_dir, out_dir = tmp_path / "processed", tmp_path / "processed" / "preprocessed"
    row = {"id": "val_00001", "text": "Pin bt", "n_star": "3", "has_others": "0",
           **{a: NONE for a in ASPECTS}}
    write_gold(pd.DataFrame([row], columns=GOLD_COLUMNS), gold_dir / "gold_val.csv")
    return write_preprocessed_splits(gold_dir, out_dir, splits=("val",))[0]


def test_read_preprocessed_roundtrip_keeps_none_as_string(tmp_path):
    out = read_preprocessed(_write_one_split(tmp_path))
    assert list(out.columns) == GOLD_COLUMNS + ["text_norm"]
    assert out.loc[0, "text_norm"] == "pin bình thường"
    assert out.loc[0, "SCREEN"] == NONE          # "none" không bị đổi thành NaN


def test_read_preprocessed_rejects_missing_text_norm(tmp_path):
    path = _write_one_split(tmp_path)
    pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns="text_norm").to_csv(
        path, index=False
    )
    with pytest.raises(FormatError):
        read_preprocessed(path)


def test_read_preprocessed_rejects_bad_label(tmp_path):
    path = _write_one_split(tmp_path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, "CAMERA"] = "tốt"
    df.to_csv(path, index=False)
    with pytest.raises(FormatError):
        read_preprocessed(path)
