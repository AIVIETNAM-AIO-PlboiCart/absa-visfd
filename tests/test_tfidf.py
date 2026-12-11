"""Test cho src/tfidf: format output, khía cạnh chỉ 1 lớp, save/load, chạy thử nghiệm."""
import pandas as pd

from src.common.io import read_pred, write_pred
from src.common.labels import ASPECTS, NONE, PRED_COLUMNS, VALID_VALUES
from src.tfidf.model import TfidfABSA
from src.tfidf.run_experiments import MAIN_COLS, evaluate_config, to_markdown
from src.tfidf.train import load_all_configs, load_config, model_filename, pred_filename
import src.tfidf.train as train_module

TEXTS = ["Pin trâu, máy mượt", "Pin yếu quá", "Camera đẹp", "Camera mờ, giá đắt",
         "Máy lag, pin tụt nhanh", "Giá rẻ, pin ổn"] * 4


def _labels():
    rows = []
    for t in TEXTS:
        r = {a: NONE for a in ASPECTS}  # STORAGE luôn none -> khía cạnh 1 lớp
        if "pin" in t.lower():
            r["BATTERY"] = "negative" if ("yếu" in t or "tụt" in t) else "positive"
        if "camera" in t.lower():
            r["CAMERA"] = "positive" if "đẹp" in t else "negative"
        if "giá" in t.lower():
            r["PRICE"] = "positive" if "rẻ" in t else "negative"
        rows.append(r)
    return pd.DataFrame(rows)


def _cfg(**kw):
    cfg = {"features": [{"analyzer": "word", "ngram_range": [1, 2]}],
           "clf": "lr", "C": 1.0, "class_weight": "balanced", "normalize": "none"}
    cfg.update(kw)
    return cfg


def test_predict_format_and_write(tmp_path):
    model = TfidfABSA(_cfg()).fit(TEXTS, _labels())
    pred = model.predict(TEXTS)
    assert list(pred.columns) == ASPECTS
    assert len(pred) == len(TEXTS)
    assert pred.isin(VALID_VALUES).all().all()
    assert (pred["STORAGE"] == NONE).all()

    pred.insert(0, "id", [f"val_{i + 1:05d}" for i in range(len(TEXTS))])
    write_pred(pred, tmp_path / "pred.csv")
    assert list(read_pred(tmp_path / "pred.csv").columns) == PRED_COLUMNS


def test_svm_and_char_features():
    cfg = _cfg(clf="svm", features=[{"analyzer": "word"},
                                    {"analyzer": "char_wb", "ngram_range": [2, 4]}])
    pred = TfidfABSA(cfg).fit(TEXTS, _labels()).predict(TEXTS)
    assert pred.isin(VALID_VALUES).all().all()


def test_predict_single_string():
    model = TfidfABSA(_cfg()).fit(TEXTS, _labels())
    one = model.predict("Pin yếu quá")
    assert len(one) == 1
    assert one.equals(model.predict(["Pin yếu quá"]))


def test_save_load_same_prediction(tmp_path):
    model = TfidfABSA(_cfg()).fit(TEXTS, _labels())
    model.save(tmp_path / "m.joblib")
    back = TfidfABSA.load(tmp_path / "m.joblib")
    assert back.predict(TEXTS).equals(model.predict(TEXTS))


def test_default_config_and_filename():
    assert load_config("default")["clf"] in {"lr", "svm"}
    assert pred_filename("default", "val") == "pred_tfidf_val.csv"
    assert pred_filename("char", "val") == "pred_tfidf_char_val.csv"
    assert model_filename("combo_prep", "tfidf") == "model_tfidf.joblib"
    assert model_filename("combo_prep") == "combo_prep.joblib"


def test_test_run_fits_on_train_and_val(monkeypatch, tmp_path):
    frames = {}
    for split, prefix in [("train", "train"), ("val", "val"), ("test", "test")]:
        frame = _labels().iloc[:2].copy()
        frame.insert(0, "text", [f"{prefix} text 1", f"{prefix} text 2"])
        frame.insert(0, "id", [f"{prefix}_00001", f"{prefix}_00002"])
        frames[split] = frame

    seen = {}

    def fake_fit_predict(cfg, fit, target):
        seen["fit_ids"] = list(fit["id"])
        pred = pd.DataFrame({a: [NONE] * len(target) for a in ASPECTS})
        pred.insert(0, "id", target["id"].to_numpy())
        return object(), pred, 0.0, 0.0

    monkeypatch.setattr(train_module, "load_config", lambda name: _cfg())
    monkeypatch.setattr(train_module, "load_split", lambda split: frames[split])
    monkeypatch.setattr(train_module, "fit_predict", fake_fit_predict)
    monkeypatch.setattr(train_module, "get_path", lambda name: tmp_path)
    monkeypatch.setattr(train_module, "write_pred", lambda pred, path: None)

    train_module.run("default", "test", save_model=False)

    assert seen["fit_ids"] == ["train_00001", "train_00002", "val_00001", "val_00002"]


def test_all_configs_fit():
    """Mọi cấu hình trong configs.yaml (kể cả cấu hình có tiền xử lý) đều train được."""
    for name, cfg in load_all_configs().items():
        pred = TfidfABSA(cfg).fit(TEXTS, _labels()).predict(TEXTS)
        assert pred.isin(VALID_VALUES).all().all(), name


def test_evaluate_config_and_markdown():
    gold = _labels()
    gold.insert(0, "text", TEXTS)
    gold.insert(0, "id", [f"val_{i + 1:05d}" for i in range(len(TEXTS))])
    rows = [evaluate_config(n, _cfg(C=c), gold, gold) for n, c in [("a", 1.0), ("b", 10.0)]]
    assert 0 <= rows[0]["joint_micro_f1"] <= 1
    assert "joint_f1_STORAGE" in rows[0] and rows[0]["n_features"] > 0
    md = to_markdown(pd.DataFrame(rows))
    assert md.splitlines()[0] == "| " + " | ".join(MAIN_COLS) + " |"
    assert len(md.splitlines()) == 4
