"""API FastAPI cho ABSA: tiền xử lý + rule-based (A), TF-IDF (B), BamiBERT M1/M3/M6/BiLSTM (C).

Chạy từ gốc repo:
    uvicorn src.api.main:app --reload --port 8000
    # Tài liệu tương tác: http://localhost:8000/docs

Biến môi trường (đặt trong .env hoặc trên dòng lệnh):
    ABSA_DEMO_MODELS=m1,m3,m6,bilstm   # các model của C cần nạp (mặc định cả 4)
    ABSA_DEMO_SOURCE=auto              # auto: có models/<run>/best_model.pt thì dùng, không thì tải HF Hub
                                       # local: chỉ dùng checkpoint local; hub: chỉ tải từ HF Hub
    ABSA_DEMO_NO_BERT=1                # không dùng BamiBERT (không cần torch/model)
    ABSA_DEMO_TFIDF=models/tfidf/model_tfidf.joblib   # model TF-IDF của B (đây là mặc định)
"""
from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.inference import (
    BAMIBERT_MODELS,
    analyze,
    aspect_summary,
    load_all_bamibert,
    load_tfidf,
    predict_many,
    to_pairs,
)
from src.common.labels import ASPECTS, ASPECT_VI, SENTIMENT_VI

app = FastAPI(
    title="ABSA UIT-ViSFD",
    description="Phân tích cảm xúc theo khía cạnh cho bình luận điện thoại tiếng Việt.",
    version="0.2.0",
)

_state: dict = {"berts": {}, "errors": {}, "loaded": False}
_tfidf_state: dict = {"model": None, "error": None, "loaded": False}


def get_berts() -> dict:
    """Nạp các model của C một lần (lười). Model lỗi được báo ở /health, không làm sập API."""
    if not _state["loaded"]:
        _state["loaded"] = True
        if os.environ.get("ABSA_DEMO_NO_BERT"):
            _state["errors"] = {"*": "Đã tắt BamiBERT (ABSA_DEMO_NO_BERT)"}
        else:
            models = [m.strip() for m in os.environ.get("ABSA_DEMO_MODELS", ",".join(BAMIBERT_MODELS)).split(",") if m.strip()]
            _state["berts"], _state["errors"] = load_all_bamibert(
                models=models, source=os.environ.get("ABSA_DEMO_SOURCE", "auto")
            )
    return _state["berts"]


def get_tfidf():
    """Nạp TF-IDF một lần (lười). Thiếu file model thì báo qua /health, không làm sập API."""
    if not _tfidf_state["loaded"]:
        _tfidf_state["loaded"] = True
        try:
            _tfidf_state["model"] = load_tfidf(os.environ.get("ABSA_DEMO_TFIDF") or None)
        except Exception as exc:  # noqa: BLE001
            _tfidf_state["error"] = f"{type(exc).__name__}: {exc}"
    return _tfidf_state["model"]


Method = Literal["rule_based", "tfidf", "bamibert", "m1", "m3", "m6", "bilstm", "all"]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, examples=["Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ, giá hơi chát"])
    method: Method = "all"  # "bamibert" = mọi model của C đã nạp; "m1"... = một model


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=5000)
    method: Literal["rule_based", "tfidf", "m1", "m3", "m6", "bilstm"] = "m6"


def _bert_or_503(model: str):
    berts = get_berts()
    if model not in berts:
        err = _state["errors"].get(model) or _state["errors"].get("*") or "chưa nạp"
        raise HTTPException(503, f"BamiBERT {model} chưa sẵn sàng: {err}")
    return berts[model]


def _tfidf_or_503():
    model = get_tfidf()
    if model is None:
        raise HTTPException(503, f"TF-IDF chưa sẵn sàng: {_tfidf_state['error']}")
    return model


@app.get("/health")
def health() -> dict:
    berts = get_berts()
    tfidf = get_tfidf()
    return {
        "status": "ok",
        "rule_based": True,
        "tfidf": None if tfidf is None else {"config": getattr(tfidf, "config_name", None)},
        "tfidf_error": _tfidf_state["error"],
        "bamibert": {m: {"source": b.source, **b.info} for m, b in berts.items()},
        "bamibert_errors": _state["errors"],
    }


@app.get("/labels")
def labels() -> dict:
    return {"aspects": ASPECTS, "aspect_vi": ASPECT_VI, "sentiment_vi": SENTIMENT_VI}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    m = req.method
    if m in BAMIBERT_MODELS:
        return analyze(req.text, use_rule=False, berts={m: _bert_or_503(m)})
    if m == "tfidf":
        return analyze(req.text, use_rule=False, tfidf=_tfidf_or_503())
    if m == "rule_based":
        return analyze(req.text)
    berts = get_berts()
    if m == "bamibert":
        if not berts:
            raise HTTPException(503, f"Chưa nạp được model nào của C: {_state['errors']}")
        return analyze(req.text, use_rule=False, berts=berts)
    return analyze(req.text, tfidf=get_tfidf(), berts=berts)  # all: mọi thứ đang có


@app.post("/predict/batch")
def predict_batch(req: BatchRequest) -> dict:
    m = req.method
    if m in BAMIBERT_MODELS:
        rows = predict_many(req.texts, method="bamibert", bert=_bert_or_503(m))
    elif m == "tfidf":
        rows = predict_many(req.texts, method="tfidf", tfidf=_tfidf_or_503())
    else:
        rows = predict_many(req.texts, method="rule_based")
    return {
        "method": m,
        "n": len(rows),
        "results": [{"text": t, "labels": r, "pairs": to_pairs(r)} for t, r in zip(req.texts, rows)],
        "summary": aspect_summary(rows),
    }
