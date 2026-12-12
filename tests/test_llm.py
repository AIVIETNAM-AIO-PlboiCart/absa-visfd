"""Test phần LLM bằng LLM giả: không gọi API, không tốn tiền, không cần dữ liệu thật."""
import json

import pandas as pd
import pytest

from src.common.io import read_pred
from src.common.labels import ASPECTS
from src.llm import predict
from src.llm.parse import parse_response

ALL_NONE = {a: "none" for a in ASPECTS}


def test_parse_json_chuan():
    raw = json.dumps({**ALL_NONE, "BATTERY": "positive", "CAMERA": "negative"})
    labels, warns = parse_response(raw)
    assert labels == {**ALL_NONE, "BATTERY": "positive", "CAMERA": "negative"}
    assert warns == []


def test_parse_co_markdown_va_chu_thua():
    raw = 'Kết quả:\n```json\n{"screen": "Tích cực", "Giá": "NEGATIVE", "SER&ACC": "neutral"}\n```'
    labels, warns = parse_response(raw)
    assert labels["SCREEN"] == "positive"
    assert labels["PRICE"] == "negative"
    assert labels["SER&ACC"] == "neutral"
    assert labels["CAMERA"] == "none"
    assert any("thiếu khóa" in w for w in warns)


@pytest.mark.parametrize("raw", ["", "xin lỗi, tôi không làm được", "[1, 2]", '{"SCREEN": '])
def test_parse_hong_thi_tat_ca_none(raw):
    labels, warns = parse_response(raw)
    assert labels == ALL_NONE
    assert warns


def test_parse_gia_tri_la():
    labels, warns = parse_response('{"SCREEN": "rất tốt", "PRICE": "positive"}')
    assert labels["SCREEN"] == "none" and labels["PRICE"] == "positive"
    assert any("giá trị lạ" in w for w in warns)


def test_prompt_zeroshot_co_du_khia_canh():
    prompt = predict.load_prompt("zeroshot")
    for a in ASPECTS:
        assert a in prompt


class FakeLLM:
    """Khen pin nếu câu có chữ 'pin'; lỗi một lần với câu có chữ 'lỗi'."""

    def __init__(self):
        self.calls = []
        self.failed = set()

    def __call__(self, system, text):
        self.calls.append(text)
        if "lỗi" in text and text not in self.failed:
            self.failed.add(text)
            raise RuntimeError("429 giả")
        out = dict(ALL_NONE)
        if "pin" in text:
            out["BATTERY"] = "positive"
        return json.dumps(out)


@pytest.fixture
def data():
    return pd.DataFrame({"id": ["val_00001", "val_00002", "val_00003"],
                         "text": ["pin trâu", "máy đẹp", "pin lỗi"]})


def test_run_va_cache(tmp_path, data, monkeypatch):
    monkeypatch.setattr(predict.time, "sleep", lambda s: None)
    llm = FakeLLM()
    cache = tmp_path / "raw.jsonl"
    pred, stats = predict.run(data, llm, "sys", cache)
    assert list(pred["id"]) == list(data["id"])
    assert list(pred["BATTERY"]) == ["positive", "none", "positive"]
    assert stats["called"] == 3 and stats["api_error"] == 0
    assert len(llm.calls) == 4  # câu 'lỗi' được thử lại 1 lần

    # chạy lại: không gọi API nữa
    llm2 = FakeLLM()
    pred2, stats2 = predict.run(data, llm2, "sys", cache)
    assert llm2.calls == [] and stats2["cached"] == 3
    pd.testing.assert_frame_equal(pred, pred2)


def test_call_with_retry_has_three_retries_and_backoff(monkeypatch):
    calls = []
    waits = []

    def failing_llm(system, text):
        calls.append((system, text))
        raise RuntimeError("temporary failure")

    monkeypatch.setattr(predict.time, "sleep", waits.append)
    with pytest.raises(RuntimeError, match="temporary failure"):
        predict.call_with_retry(failing_llm, "system", "text")

    assert len(calls) == 4
    assert waits == [2, 4, 8]


def test_main_ghi_file_pred_dung_format(tmp_path, monkeypatch):
    processed, splits, preds, results = (tmp_path / d for d in ("processed", "splits", "pred", "res"))
    processed.mkdir()
    splits.mkdir()
    gold = pd.DataFrame({"id": ["val_00001", "val_00002", "val_00003"],
                         "text": ["pin trâu", "máy đẹp", "pin ổn"],
                         "n_star": ["5", "4", "3"], "has_others": ["0", "0", "0"],
                         **{a: ["none"] * 3 for a in ASPECTS}})
    gold.to_csv(processed / "gold_val.csv", index=False)
    (splits / "llm_subset_val_ids.txt").write_text("val_00001\nval_00003\n", encoding="utf-8")
    for key, path in [("PROCESSED_DIR", processed), ("SPLITS_DIR", splits),
                      ("PREDICTIONS_DIR", preds), ("RESULTS_DIR", results)]:
        monkeypatch.setenv(f"ABSA_{key}", str(path))
    monkeypatch.setattr(predict, "make_llm", lambda provider, model: (FakeLLM(), "fake"))

    predict.main(["--provider", "gemini"])
    pred = read_pred(preds / "pred_llm_zeroshot_val.csv")
    assert list(pred["id"]) == ["val_00001", "val_00003"]
    assert list(pred["BATTERY"]) == ["positive", "positive"]


def test_test_split_can_final():
    with pytest.raises(SystemExit):
        predict.main(["--split", "test"])
