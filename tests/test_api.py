"""Test API/demo (D) bằng checkpoint BamiBERT giả cỡ nhỏ, không cần mạng hay model thật."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.api import inference  # noqa: E402
from src.common.labels import ASPECTS, VALID_VALUES  # noqa: E402

VOCAB = ["<s>", "<pad>", "</s>", "<unk>", "pin", "trâu", "camera", "tệ", "máy", "mượt", "giá", "chát", ",", "nhưng"]


def _make_tokenizer(out_dir: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
        cls_token="<s>", sep_token="</s>",
    )
    fast.save_pretrained(out_dir)


def _make_checkpoint(tmp_path: Path, model_type: str) -> Path:
    from src.bamibert.models import build_model

    run_dir = tmp_path / ("bilstm" if model_type == "bilstm" else f"bamibert_{model_type}")
    run_dir.mkdir(parents=True)
    _make_tokenizer(run_dir / "tokenizer")
    enc_cfg = None
    if model_type != "bilstm":
        enc_cfg = transformers.XLMRobertaConfig(
            vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=64, pad_token_id=1,
        )
        enc_cfg.save_pretrained(run_dir / "encoder_config")
    cfg = {"backbone_name": "dummy", "d_model": 16, "num_heads": 2, "embed_dim": 16,
           "num_layers": 1, "vocab_size": len(VOCAB), "pad_token_id": 1, "max_length": 32,
           "use_raw_text": False}
    net = build_model(model_type, backbone_name="dummy", d_model=16, num_heads=2, embed_dim=16,
                      num_layers=1, vocab_size=len(VOCAB), pad_token_id=1, encoder_config=enc_cfg)
    ckpt = run_dir / "best_model.pt"
    torch.save({"model_type": model_type, "model_config": cfg, "model_state_dict": net.state_dict(),
                "epoch": 3, "best_score": 0.5}, ckpt)
    return ckpt


@pytest.mark.parametrize("model_type", ["m6", "m1", "bilstm"])
def test_load_and_predict(tmp_path, model_type):
    bert = inference.load_bamibert(checkpoint=_make_checkpoint(tmp_path, model_type), device="cpu")
    assert bert.model_type == model_type
    out = bert.predict(["Máy mượt, pin trâu nhưng camera tệ", ""])
    assert len(out) == 2
    for r in out:
        assert set(r["labels"]) == set(ASPECTS)
        assert all(v in VALID_VALUES for v in r["labels"].values())
        for a in ASPECTS:
            assert sum(r["probs"][a].values()) == pytest.approx(1.0, abs=1e-3)
        if model_type != "m6":
            assert r["evidence"] == {}


def test_analyze_combines_rule_and_bert(tmp_path):
    bert = inference.load_bamibert(checkpoint=_make_checkpoint(tmp_path, "m6"), device="cpu")
    res = inference.analyze("Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ, giá hơi chát", bert=bert)
    assert set(res["methods"]) == {"rule_based", "bamibert_m6"}
    rule_pairs = {(p["aspect"], p["sentiment"]) for p in res["methods"]["rule_based"]["pairs"]}
    assert ("BATTERY", "positive") in rule_pairs and ("CAMERA", "negative") in rule_pairs


def test_aspect_summary_counts():
    rows = [{a: "none" for a in ASPECTS} for _ in range(4)]
    rows[0]["BATTERY"] = "positive"
    rows[1]["BATTERY"] = "negative"
    rows[2]["BATTERY"] = "negative"
    bat = next(r for r in inference.aspect_summary(rows) if r["aspect"] == "BATTERY")
    assert (bat["mentioned"], bat["positive"], bat["negative"]) == (3, 1, 2)
    assert bat["negative_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert bat["mention_rate"] == 0.75


def test_load_all_bamibert_local(tmp_path):
    for m in ("m1", "m6"):
        _make_checkpoint(tmp_path, m)
    loaded, errors = inference.load_all_bamibert(source="local", models_dir=tmp_path)
    assert set(loaded) == {"m1", "m6"}
    assert set(errors) == {"m3", "bilstm"}
    res = inference.analyze("pin trâu nhưng camera tệ", berts=loaded)
    assert {"rule_based", "bamibert_m1", "bamibert_m6"} == set(res["methods"])


def test_fastapi_endpoints(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from src.api import main

    for m in ("m1", "m3", "m6"):
        _make_checkpoint(tmp_path, m)
    monkeypatch.setenv("ABSA_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("ABSA_DEMO_SOURCE", "local")
    monkeypatch.setenv("ABSA_DEMO_TFIDF", str(tmp_path / "missing.joblib"))
    monkeypatch.setattr(main, "_state", {"berts": {}, "errors": {}, "loaded": False})
    monkeypatch.setattr(main, "_tfidf_state", {"model": None, "error": None, "loaded": False})
    client = TestClient(main.app)

    health = client.get("/health").json()
    assert set(health["bamibert"]) == {"m1", "m3", "m6"}
    assert "bilstm" in health["bamibert_errors"]

    r = client.post("/predict", json={"text": "pin trâu nhưng camera tệ"}).json()
    assert {"rule_based", "bamibert_m1", "bamibert_m3", "bamibert_m6"} == set(r["methods"])

    one = client.post("/predict", json={"text": "pin trâu", "method": "m3"}).json()
    assert list(one["methods"]) == ["bamibert_m3"]
    assert client.post("/predict", json={"text": "pin trâu", "method": "bilstm"}).status_code == 503

    b = client.post("/predict/batch", json={"texts": ["pin trâu", "camera tệ"], "method": "m6"}).json()
    assert b["n"] == 2 and len(b["summary"]) == len(ASPECTS)

    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_fastapi_without_bert(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from src.api import main

    monkeypatch.setenv("ABSA_DEMO_NO_BERT", "1")
    monkeypatch.setenv("ABSA_DEMO_TFIDF", "/nonexistent/model.joblib")
    monkeypatch.setattr(main, "_state", {"berts": {}, "errors": {}, "loaded": False})
    monkeypatch.setattr(main, "_tfidf_state", {"model": None, "error": None, "loaded": False})
    client = TestClient(main.app)
    assert client.post("/predict", json={"text": "pin trâu", "method": "bamibert"}).status_code == 503
    r = client.post("/predict", json={"text": "pin trâu", "method": "all"}).json()
    assert list(r["methods"]) == ["rule_based"]


def _make_tfidf(tmp_path: Path) -> Path:
    import pandas as pd

    from src.tfidf.model import TfidfABSA
    from src.tfidf.train import load_config

    texts = ["pin trâu lắm", "pin tụt nhanh", "camera đẹp", "camera tệ", "giá rẻ", "giá đắt quá"] * 3
    labels = pd.DataFrame({a: ["none"] * len(texts) for a in ASPECTS})
    lab = {"pin trâu lắm": ("BATTERY", "positive"), "pin tụt nhanh": ("BATTERY", "negative"),
           "camera đẹp": ("CAMERA", "positive"), "camera tệ": ("CAMERA", "negative"),
           "giá rẻ": ("PRICE", "positive"), "giá đắt quá": ("PRICE", "negative")}
    for i, t in enumerate(texts):
        a, s = lab[t]
        labels.loc[i, a] = s
    cfg = dict(load_config("combo_prep"))
    cfg["features"] = [dict(f, min_df=1) for f in cfg["features"]]
    model = TfidfABSA(cfg).fit(texts, labels)
    path = tmp_path / "model_tfidf.joblib"
    model.save(path)
    return path


def test_tfidf_in_analyze_and_batch(tmp_path):
    tfidf = inference.load_tfidf(_make_tfidf(tmp_path))
    res = inference.analyze("Pin trâu lắm", tfidf=tfidf)
    tf = res["methods"]["tfidf"]
    assert tf["labels"]["BATTERY"] == "positive"
    assert tf["probs"]["BATTERY"]["positive"] > 0.3
    rows = inference.predict_many(["camera tệ", "giá rẻ"], method="tfidf", tfidf=tfidf)
    assert rows[0]["CAMERA"] == "negative" and rows[1]["PRICE"] == "positive"


def test_load_tfidf_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.tfidf.train"):
        inference.load_tfidf(tmp_path / "nope.joblib")


def test_fastapi_tfidf(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from src.api import main

    monkeypatch.setenv("ABSA_DEMO_NO_BERT", "1")
    monkeypatch.setenv("ABSA_DEMO_TFIDF", str(_make_tfidf(tmp_path)))
    monkeypatch.setattr(main, "_state", {"berts": {}, "errors": {}, "loaded": False})
    monkeypatch.setattr(main, "_tfidf_state", {"model": None, "error": None, "loaded": False})
    client = TestClient(main.app)
    r = client.post("/predict", json={"text": "pin trâu lắm"}).json()
    assert set(r["methods"]) == {"rule_based", "tfidf"}
    b = client.post("/predict/batch", json={"texts": ["camera tệ"], "method": "tfidf"}).json()
    assert b["results"][0]["labels"]["CAMERA"] == "negative"


def test_find_local_checkpoints_nonstandard_folders(tmp_path):
    ckpt = _make_checkpoint(tmp_path / "src", "m6")
    other = tmp_path / "downloads" / "m6_final"
    other.mkdir(parents=True)
    (other / "best_model.pt").write_bytes(ckpt.read_bytes())
    meta_only = tmp_path / "downloads" / "run_abc"
    meta_only.mkdir()
    (meta_only / "best_model.pt").write_bytes(_make_checkpoint(tmp_path / "src2", "m3").read_bytes())

    found = inference.find_local_checkpoints(models_dir=tmp_path / "nope", search_root=tmp_path / "downloads")
    assert found["m6"].parent.name == "m6_final"
    assert found["m3"].parent.name == "run_abc"  # đoán từ metadata model_type


def test_friendly_error_messages():
    class RepositoryNotFoundError(Exception):
        pass

    assert "Hugging Face" in inference.friendly_error(RepositoryNotFoundError("401 Client Error. Repository Not Found"))
    assert inference.friendly_error(FileNotFoundError("x")) == "chưa có file checkpoint"


def test_prediction_lookup_fills_models_without_checkpoint(tmp_path, monkeypatch):
    import pandas as pd

    from src.common.io import write_gold, write_pred

    gold = pd.DataFrame({"id": ["val_1", "val_2"], "text": ["Pin trâu  lắm", "Camera tệ"],
                         "n_star": ["5", "2"], "has_others": ["0", "0"], **{a: ["none", "none"] for a in ASPECTS}})
    gold.loc[0, "BATTERY"] = "positive"
    gold.loc[1, "CAMERA"] = "negative"
    write_gold(gold, tmp_path / "proc" / "gold_val.csv")
    pred = gold[["id", *ASPECTS]].copy()
    pred.loc[1, "CAMERA"] = "neutral"
    write_pred(pred, tmp_path / "pred" / "pred_bamibert_m3_val.csv")
    monkeypatch.setenv("ABSA_PROCESSED_DIR", str(tmp_path / "proc"))
    monkeypatch.setenv("ABSA_PREDICTIONS_DIR", str(tmp_path / "pred"))

    lk = inference.load_prediction_lookup("val")
    assert lk["texts"] == ["Pin trâu  lắm", "Camera tệ"]
    assert set(lk["methods"]) == {"bamibert_m3"}
    assert inference.lookup_labels(lk, "bamibert_m3", "pin trâu lắm")["BATTERY"] == "positive"  # khoảng trắng, hoa/thường
    assert inference.lookup_labels(lk, "bamibert_m3", "Camera tệ")["CAMERA"] == "neutral"
    assert inference.lookup_labels(lk, "bamibert_m3", "câu ngoài tập val") is None
    assert inference.lookup_labels(lk, "bamibert_m1", "Camera tệ") is None
