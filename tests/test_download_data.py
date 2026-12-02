"""Test cho scripts/download_data.py (A). Tự bỏ qua cho tới khi parse_label được viết.

A có thể thêm test, nhưng KHÔNG sửa test có sẵn mà chưa hỏi Leader (đây là đặc tả format).
"""
import urllib.error
from pathlib import Path

import pandas as pd
import pytest

import scripts.download_data as dl
from scripts.download_data import make_id, parse_label
from src.common.io import read_gold, write_gold
from src.common.labels import ASPECTS, GOLD_COLUMNS, NONE, SENTIMENTS


def _implemented():
    try:
        parse_label("{SCREEN#Positive};")
        return True
    except NotImplementedError:
        return False


needs_impl = pytest.mark.skipif(not _implemented(), reason="parse_label chưa được viết (việc của A)")


def test_make_id():
    assert make_id("val", 1) == "val_00001"
    assert make_id("train", 7786) == "train_07786"


@needs_impl
def test_basic_conversion():
    labels, has_others = parse_label("{SCREEN#Positive};{CAMERA#Negative};{BATTERY#Neutral};")
    assert labels["SCREEN"] == "positive"
    assert labels["CAMERA"] == "negative"
    assert labels["BATTERY"] == "neutral"
    assert set(labels) == set(ASPECTS)
    assert all(labels[a] == NONE for a in ASPECTS if a not in {"SCREEN", "CAMERA", "BATTERY"})
    assert has_others is False


@needs_impl
def test_ser_acc_aspect():
    labels, _ = parse_label("{SER&ACC#Positive};")
    assert labels["SER&ACC"] == "positive"


@needs_impl
def test_others_dropped_and_flagged():
    labels, has_others = parse_label("{OTHERS};")
    assert all(v == NONE for v in labels.values())
    assert has_others is True


@needs_impl
def test_unknown_aspect_raises():
    with pytest.raises(ValueError):
        parse_label("{WIFI#Positive};")


@needs_impl
def test_unknown_sentiment_raises():
    with pytest.raises(ValueError):
        parse_label("{SCREEN#Great};")


@needs_impl
@pytest.mark.parametrize("label", [
    "abc {SCREEN#Positive}; trailing",      # chữ rác quanh tag
    "{SCREEN#Positive",                     # thiếu }
    "{SCREEN#Positive}",                    # thiếu ;
    "{SCREEN#Positive};{CAMERA#Negative",   # tag cuối bị cắt cụt
    "{SCREEN#Positive}{CAMERA#Negative};",  # thiếu ; giữa hai tag
    "garbage",
    "",
    "   ",
])
def test_malformed_label_raises(label):
    with pytest.raises(ValueError):
        parse_label(label)


@needs_impl
def test_whitespace_between_tags_allowed():
    labels, has_others = parse_label(" {SCREEN#Positive}; {OTHERS};\n")
    assert labels["SCREEN"] == "positive"
    assert has_others is True


def test_print_stats_counts_every_sentiment(capsys):
    # Mỗi cảm xúc trong SENTIMENTS phải được đếm đúng (bắt lỗi kiểu gõ sai 'positve').
    rows = []
    for i, s in enumerate(["positive", "positive", "negative", "neutral"], start=1):
        rec = {"id": make_id("train", i), "has_others": 0, **{a: NONE for a in ASPECTS}}
        rec["BATTERY"] = s
        rows.append(rec)
    dl.print_stats("train", pd.DataFrame(rows), [])

    out = capsys.readouterr().out
    assert f"({' / '.join(SENTIMENTS)})" in out
    battery = next(line for line in out.splitlines() if line.strip().startswith("BATTERY"))
    assert battery.split()[1:] == ["2", "/", "1", "/", "1"]
    screen = next(line for line in out.splitlines() if line.strip().startswith("SCREEN"))
    assert screen.split()[1:] == ["0", "/", "0", "/", "0"]


@needs_impl
def test_all_rows_conflict_keeps_columns(capsys):
    # Mọi dòng đều conflict -> gold rỗng nhưng vẫn đủ cột, print_stats không crash.
    raw = pd.DataFrame({
        "comment": ["a", "b"],
        "n_star": [5, 1],
        "label": ["{SCREEN#Positive};{SCREEN#Negative};"] * 2,
    })
    gold, conflict_ids = dl.convert_split(raw, "dev")
    assert len(gold) == 0
    assert list(gold.columns) == GOLD_COLUMNS
    assert conflict_ids == ["val_00001", "val_00002"]

    dl.print_stats("dev", gold, conflict_ids)
    assert "SCREEN" in capsys.readouterr().out


# ---- convert_split ----

def _raw(*rows):
    "rows: (comment, n_star, label)"
    return pd.DataFrame(rows, columns=["comment", "n_star", "label"])


@needs_impl
def test_convert_split_full_row(tmp_path):
    text = "  Pin trâu 😍, màn hình đẹp!!\nnhưng camera hơi tệ  "   # khoảng trắng, emoji, xuống dòng
    raw = _raw(
        (text, 4, "{BATTERY#Positive};{SCREEN#Positive};{CAMERA#Negative};{OTHERS};"),
        ("Bình thường", 3, "{GENERAL#Neutral};"),
    )
    gold, conflict_ids = dl.convert_split(raw, "dev")

    assert conflict_ids == []
    assert list(gold.columns) == GOLD_COLUMNS
    row = gold.iloc[0]
    assert row["id"] == "val_00001"                 # dev -> val, đếm từ 1
    assert row["text"] == text                      # giữ nguyên văn, không tiền xử lý
    assert row["n_star"] == 4
    assert row["has_others"] == 1
    assert (row["BATTERY"], row["SCREEN"], row["CAMERA"]) == ("positive", "positive", "negative")
    assert all(row[a] == NONE for a in ASPECTS if a not in {"BATTERY", "SCREEN", "CAMERA"})
    assert gold.iloc[1]["has_others"] == 0

    # Đi qua được write_gold/read_gold và text không đổi sau khi ghi ra CSV.
    path = tmp_path / "gold_val.csv"
    write_gold(gold, path)
    back = read_gold(path)
    assert back["text"].tolist() == gold["text"].tolist()
    assert back["id"].tolist() == ["val_00001", "val_00002"]


@needs_impl
def test_convert_split_preserves_rows_and_ids():
    # Dòng 2 conflict bị bỏ: không mất dòng nào ngoài conflict, id giữ số dòng gốc (nhảy cóc).
    raw = _raw(
        ("a", 5, "{SCREEN#Positive};"),
        ("b", 1, "{SCREEN#Positive};{SCREEN#Negative};"),
        ("c", 3, "{OTHERS};"),
    )
    gold, conflict_ids = dl.convert_split(raw, "train")

    assert len(gold) + len(conflict_ids) == len(raw)
    assert gold["id"].tolist() == ["train_00001", "train_00003"]   # KHÔNG đánh lại thành 00002
    assert conflict_ids == ["train_00002"]
    # id trỏ đúng dòng gốc: số trong id = vị trí dòng trong file raw (đếm từ 1).
    for _, r in gold.iterrows():
        assert r["text"] == raw.iloc[int(r["id"].split("_")[1]) - 1]["comment"]


def test_load_raw_missing_column_exits(tmp_path):
    # Cột "label" bị đổi tên -> dừng với thông báo nêu rõ cột thiếu.
    pd.DataFrame({"comment": ["a"], "n_star": [5], "nhan": ["{SCREEN#Positive};"]}) \
        .to_csv(tmp_path / "Dev.csv", index=False)
    with pytest.raises(SystemExit, match="thiếu cột \\['label'\\]"):
        dl.load_raw(tmp_path, "dev")


def test_load_raw_checks_columns_before_row_count(tmp_path):
    # Đủ cột nhưng sai số dòng -> báo lỗi số dòng, không phải lỗi cột.
    pd.DataFrame({"comment": ["a"], "n_star": [5], "label": ["{SCREEN#Positive};"]}) \
        .to_csv(tmp_path / "Dev.csv", index=False)
    with pytest.raises(SystemExit, match="dòng"):
        dl.load_raw(tmp_path, "dev")


# ---- Fallback Hugging Face (không gọi mạng) ----

def _fake_hf_frame():
    # Dòng xếp lộn xộn; index đánh liên tục qua các split như bản HF thật.
    return pd.DataFrame({
        "dataset": ["UIT-ViSFD"] * 6,
        "type":    ["dev", "train", "test", "train", "dev", "test"],
        "index":   [3, 1, 5, 0, 2, 4],
        "comment": ["d1", "t1", "s1", "t0", "d0", "s0"],
        "n_star":  [5, 4, 3, 2, 1, 5],
        "date_time": ["x"] * 6,
        "label":   ["{OTHERS};"] * 6,
    })


def test_split_hf_frame():
    parts = dl.split_hf_frame(_fake_hf_frame())
    assert set(parts) == {"train", "dev", "test"}
    assert parts["train"]["comment"].tolist() == ["t0", "t1"]
    assert parts["dev"]["comment"].tolist() == ["d0", "d1"]
    assert parts["test"]["comment"].tolist() == ["s0", "s1"]
    for part in parts.values():
        assert list(part.columns) == ["index", "comment", "n_star", "date_time", "label"]
        assert part["index"].tolist() == [0, 1]   # đánh lại từ 0 như file GitHub


def test_split_hf_frame_unknown_type_raises():
    df = _fake_hf_frame()
    df.loc[0, "type"] = "validation"
    with pytest.raises(dl.DownloadError):
        dl.split_hf_frame(df)


def _github_fails(raw_dir):
    raise dl.DownloadError("giả lập GitHub lỗi")


def test_fallback_when_github_fails(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(dl, "fetch_github", _github_fails)
    monkeypatch.setattr(dl, "fetch_hf", lambda raw_dir: calls.append(raw_dir))
    dl.download_raw(tmp_path)
    assert calls == [tmp_path]


def test_no_fallback_when_github_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "fetch_github", lambda raw_dir: None)
    monkeypatch.setattr(dl, "fetch_hf", lambda raw_dir: pytest.fail("không được gọi HF"))
    dl.download_raw(tmp_path)


def test_both_sources_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "fetch_github", _github_fails)
    monkeypatch.setattr(dl, "fetch_hf", _github_fails)
    with pytest.raises(SystemExit):
        dl.download_raw(tmp_path)


def test_github_network_error_becomes_download_error(monkeypatch):
    # Lỗi mạng thật (URLError là OSError) phải thành DownloadError để fallback bắt được.
    def boom(*args, **kwargs):
        raise urllib.error.URLError("mạng lỗi")
    monkeypatch.setattr(dl.urllib.request, "urlopen", boom)
    with pytest.raises(dl.DownloadError):
        dl.fetch_github(Path("unused"))


def test_fetch_hf_writes_raw_files(tmp_path, monkeypatch):
    data = _fake_hf_frame().to_csv(index=False).encode("utf-8")
    monkeypatch.setattr(dl, "_http_get", lambda url: data)
    dl.fetch_hf(tmp_path)
    for name in dl.RAW_FILES.values():
        assert (tmp_path / name).exists()
    dev = pd.read_csv(tmp_path / "Dev.csv")
    assert dev["comment"].tolist() == ["d0", "d1"]
