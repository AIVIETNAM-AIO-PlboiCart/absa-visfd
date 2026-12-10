"""Suy luận cho API và demo: tiền xử lý (A), rule-based (A), TF-IDF (B), BamiBERT (C).

Module này chỉ GỌI LẠI code của A và C, không viết lại luật hay kiến trúc model:
- tiền xử lý: ``src.preprocessing.preprocess_text`` (giống hệt lúc train);
- rule-based: ``src.rule_based.predict_text``;
- TF-IDF + LR: ``src.tfidf.model.TfidfABSA`` (file ``models/tfidf/model_tfidf.joblib`` do B sinh);
- BamiBERT: ``src.bamibert`` (``build_model``, ``load_tokenizer``, ``resolve_hub_checkpoint``).

Cách dùng:
    from src.api.inference import analyze, load_bamibert, load_tfidf
    bert = load_bamibert(checkpoint="models/bamibert_m6/best_model.pt")   # hoặc model="m6" để tải từ HF Hub
    tfidf = load_tfidf()                                                  # models/tfidf/model_tfidf.joblib
    analyze("Pin trâu nhưng camera tệ", bert=bert, tfidf=tfidf)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.common.labels import ASPECTS, ASPECT_VI, NONE, SENTIMENT_VI
from src.preprocessing import preprocess_text
from src.rule_based import predict_text as rule_predict_text

BAMIBERT_MODELS = ["m1", "m3", "m6", "bilstm"]
BAMIBERT_LABEL = {"m1": "M1", "m3": "M3", "m6": "M6", "bilstm": "BiLSTM"}
# Thứ tự lớp trong joint_log_probs của BamiBERT (xem src/bamibert/dataset.py: LABEL2ID)
_JOINT_CLASSES = [NONE, "positive", "negative", "neutral"]


# ---------------------------------------------------------------------------
# BamiBERT
# ---------------------------------------------------------------------------
@dataclass
class BamiBertPredictor:
    """Model BamiBERT đã nạp sẵn, dùng lại cho mọi bình luận."""

    model: object
    tokenizer: object
    model_type: str
    max_length: int
    use_raw_text: bool
    device: object
    source: str
    info: dict = field(default_factory=dict)

    def predict(self, texts: list[str], batch_size: int = 16, evidence_top_k: int = 3) -> list[dict]:
        """Danh sách bình luận THÔ -> mỗi bình luận một dict:

        ``{"labels": {aspect: nhãn}, "probs": {aspect: {nhãn: xác suất}}, "evidence": {aspect: [token, ...]}}``

        ``evidence`` chỉ có với M6 (token có trọng số MIL cao nhất cho khía cạnh được dự đoán).
        """
        import torch

        inputs = [t if self.use_raw_text else preprocess_text(t) for t in texts]
        results: list[dict] = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(inputs), batch_size):
                chunk = inputs[start:start + batch_size]
                # Bình luận rỗng: thay bằng "." để model luôn có token hợp lệ.
                chunk = [c if c.strip() else "." for c in chunk]
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=None)
                probs = out["joint_log_probs"].float().exp().cpu()  # (B, A, 4)
                pred_ids = probs.argmax(dim=-1)
                mil = out.get("mil_weights")
                for b in range(len(chunk)):
                    labels, prob_map, evidence = {}, {}, {}
                    for a, aspect in enumerate(ASPECTS):
                        labels[aspect] = _JOINT_CLASSES[int(pred_ids[b, a])]
                        prob_map[aspect] = {
                            cls: round(float(probs[b, a, k]), 4) for k, cls in enumerate(_JOINT_CLASSES)
                        }
                        if mil is not None and labels[aspect] != NONE:
                            evidence[aspect] = self._top_tokens(
                                input_ids[b], attention_mask[b], mil[b, a], evidence_top_k
                            )
                    results.append({"labels": labels, "probs": prob_map, "evidence": evidence})
        return results

    def _top_tokens(self, ids, mask, weights, k: int) -> list[str]:
        special = set(getattr(self.tokenizer, "all_special_ids", []) or [])
        cand = []
        for i in range(int(mask.sum())):
            tid = int(ids[i])
            if tid in special:
                continue
            cand.append((float(weights[i]), tid))
        cand.sort(reverse=True)
        tokens = []
        for _, tid in cand[:k]:
            tok = self.tokenizer.convert_ids_to_tokens(tid)
            tok = str(tok).replace("▁", "").replace("Ġ", "").replace("</w>", "").strip()
            if tok and tok not in tokens:
                tokens.append(tok)
        return tokens


def load_bamibert(
    checkpoint: str | Path | None = None,
    model: str = "m6",
    repo_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
) -> BamiBertPredictor:
    """Nạp checkpoint BamiBERT fine-tune của C.

    - ``checkpoint``: đường dẫn ``best_model.pt`` local (thư mục cha có ``tokenizer/``, ``encoder_config/``).
    - Không truyền ``checkpoint``: tải ``model`` từ HF Hub theo ``repo_id``/``revision``
      (mặc định ``hf_model_repo``/``hf_model_revision`` trong ``configs/paths.yaml``), cần ``HF_TOKEN`` nếu repo private.

    Logic dựng model giống ``src.bamibert.predict.run_prediction``.
    """
    import torch
    from transformers import AutoConfig

    from src.bamibert.artifacts import (
        load_tokenizer,
        resolve_hub_checkpoint,
        validate_finetuned_checkpoint,
    )
    from src.bamibert.dataset import DEFAULT_BACKBONE
    from src.bamibert.models import build_model
    from src.common.config import get_setting

    if checkpoint:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")
        source = str(ckpt_path)
    else:
        repo_id = repo_id or get_setting("hf_model_repo")
        revision = revision or get_setting("hf_model_revision")
        if not repo_id:
            raise ValueError("Cần checkpoint local hoặc hf_model_repo trong configs/paths.yaml")
        ckpt_path = resolve_hub_checkpoint(
            repo_id=repo_id,
            model_type=model,
            revision=revision,
            token=os.environ.get("HF_TOKEN") or None,
        )
        source = f"{repo_id}@{revision or 'main'}/{model}"

    info = validate_finetuned_checkpoint(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = ckpt["model_type"]
    cfg = ckpt.get("model_config", {})
    backbone_name = cfg.get("backbone_name", DEFAULT_BACKBONE)
    backbone_revision = cfg.get("backbone_revision")

    local_tok = ckpt_path.parent / "tokenizer"
    tokenizer = (
        load_tokenizer(local_tok)
        if local_tok.exists()
        else load_tokenizer(backbone_name, revision=backbone_revision)
    )

    encoder_config = None
    if model_type != "bilstm":
        local_cfg = ckpt_path.parent / "encoder_config"
        if local_cfg.exists():
            encoder_config = AutoConfig.from_pretrained(local_cfg)
        else:
            kwargs = {"revision": backbone_revision} if backbone_revision else {}
            encoder_config = AutoConfig.from_pretrained(backbone_name, **kwargs)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = build_model(
        model_type=model_type,
        backbone_name=backbone_name,
        backbone_revision=backbone_revision,
        num_aspects=int(cfg.get("num_aspects", len(ASPECTS))),
        d_model=int(cfg.get("d_model", 256)),
        num_heads=int(cfg.get("num_heads", 4)),
        embed_dim=int(cfg.get("embed_dim", 256)),
        num_layers=int(cfg.get("num_layers", 2)),
        vocab_size=int(cfg.get("vocab_size", 20481)),
        pad_token_id=int(cfg.get("pad_token_id", 1)),
        dropout=float(cfg.get("dropout", 0.1)),
        encoder_config=encoder_config,
    ).to(dev)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    del ckpt

    return BamiBertPredictor(
        model=net,
        tokenizer=tokenizer,
        model_type=model_type,
        max_length=int(cfg.get("max_length", 256)),
        use_raw_text=bool(cfg.get("use_raw_text", False)),
        device=dev,
        source=source,
        info={"epoch": info.get("epoch"), "best_score": info.get("best_score")},
    )


def local_checkpoint_path(model: str, models_dir: str | Path | None = None) -> Path:
    """Đường dẫn best_model.pt mà ``src.bamibert.train`` ghi ra: models/bilstm/ hoặc models/bamibert_<model>/."""
    from src.common.config import get_path

    base = Path(models_dir) if models_dir else get_path("models_dir")
    run_name = "bilstm" if model == "bilstm" else f"bamibert_{model}"
    return base / run_name / "best_model.pt"


def load_all_bamibert(
    models: list[str] | None = None,
    source: str = "auto",
    models_dir: str | Path | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
) -> tuple[dict[str, BamiBertPredictor], dict[str, str]]:
    """Nạp nhiều model của C cùng lúc. Trả về ``({model: predictor}, {model: lỗi})``.

    ``source``: ``local`` (models/<run>/best_model.pt), ``hub`` (HF Hub) hoặc ``auto``
    (có checkpoint local thì dùng, không thì tải từ Hub).
    Một model lỗi không ảnh hưởng các model còn lại.
    """
    loaded: dict[str, BamiBertPredictor] = {}
    errors: dict[str, str] = {}
    for m in models or BAMIBERT_MODELS:
        local = local_checkpoint_path(m, models_dir)
        try:
            if source == "local" or (source == "auto" and local.is_file()):
                if not local.is_file():
                    raise FileNotFoundError(f"Chưa có {local}")
                loaded[m] = load_bamibert(checkpoint=local)
            else:
                loaded[m] = load_bamibert(model=m, repo_id=repo_id, revision=revision)
        except Exception as exc:  # noqa: BLE001
            errors[m] = f"{type(exc).__name__}: {exc}"
    return loaded, errors


# ---------------------------------------------------------------------------
# TF-IDF + Logistic Regression (B)
# ---------------------------------------------------------------------------
def default_tfidf_path() -> Path:
    from src.common.config import get_path

    return get_path("models_dir") / "tfidf" / "model_tfidf.joblib"


def load_tfidf(path: str | Path | None = None):
    """Nạp model TF-IDF của B (``TfidfABSA``). Sinh file bằng:
    ``python -m src.tfidf.train --config combo_prep --split val --name tfidf``.

    Chỉ nạp file tự sinh hoặc của nhóm: joblib/pickle có thể chạy code khi load.
    """
    from src.tfidf.model import TfidfABSA

    path = Path(path) if path else default_tfidf_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Sinh model: "
            "python -m src.tfidf.train --config combo_prep --split val --name tfidf"
        )
    return TfidfABSA.load(path)


def tfidf_predict(model, texts: list[str]) -> list[dict]:
    """TF-IDF -> mỗi bình luận ``{"labels": ..., "probs": ...}`` (probs nếu classifier có predict_proba)."""
    labels_df = model.predict(list(texts))
    probs_by_aspect: dict[str, list[dict]] = {}
    try:
        X = model._transform(list(texts))
        for a in ASPECTS:
            clf = model.classifiers[a]
            if hasattr(clf, "predict_proba"):
                P = clf.predict_proba(X)
                probs_by_aspect[a] = [
                    {str(c): round(float(P[i, k]), 4) for k, c in enumerate(clf.classes_)}
                    for i in range(len(texts))
                ]
    except Exception:  # noqa: BLE001 - xác suất chỉ để hiển thị, lỗi thì bỏ qua
        probs_by_aspect = {}
    out = []
    for i, row in enumerate(labels_df.to_dict("records")):
        res = {"labels": {a: str(row[a]) for a in ASPECTS}}
        if probs_by_aspect:
            res["probs"] = {a: probs_by_aspect[a][i] for a in probs_by_aspect}
        out.append(res)
    return out


# ---------------------------------------------------------------------------
# Kết quả gộp cho API / demo
# ---------------------------------------------------------------------------
def to_pairs(labels: dict[str, str]) -> list[dict]:
    """{aspect: nhãn} -> danh sách cặp (khía cạnh, cảm xúc) bỏ ``none``, kèm tên tiếng Việt."""
    return [
        {
            "aspect": a,
            "aspect_vi": ASPECT_VI[a],
            "sentiment": labels[a],
            "sentiment_vi": SENTIMENT_VI[labels[a]],
        }
        for a in ASPECTS
        if labels.get(a, NONE) != NONE
    ]


def analyze(
    text: str,
    bert: BamiBertPredictor | None = None,
    use_rule: bool = True,
    tfidf=None,
    berts: dict[str, BamiBertPredictor] | None = None,
) -> dict:
    """Một bình luận thô -> văn bản đã chuẩn hóa + kết quả rule-based, TF-IDF và mọi model BamiBERT có.

    ``berts``: nhiều model của C (vd. từ ``load_all_bamibert``), mỗi model một khóa ``bamibert_<model>``.
    ``bert``: một model (cách gọi cũ).
    """
    out: dict = {"text": text, "text_norm": preprocess_text(text), "methods": {}}
    if use_rule:
        t0 = time.perf_counter()
        labels = rule_predict_text(text)
        out["methods"]["rule_based"] = {
            "labels": labels,
            "pairs": to_pairs(labels),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    if tfidf is not None:
        t0 = time.perf_counter()
        res = tfidf_predict(tfidf, [text])[0]
        out["methods"]["tfidf"] = {
            **res,
            "pairs": to_pairs(res["labels"]),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    all_berts = list((berts or {}).values()) + ([bert] if bert is not None else [])
    for b in all_berts:
        t0 = time.perf_counter()
        res = b.predict([text])[0]
        out["methods"][f"bamibert_{b.model_type}"] = {
            **res,
            "pairs": to_pairs(res["labels"]),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    return out


def predict_many(
    texts: list[str], method: str = "rule_based", bert: BamiBertPredictor | None = None, tfidf=None
) -> list[dict[str, str]]:
    """Nhiều bình luận -> danh sách {aspect: nhãn}.

    ``method``: ``rule_based``, ``tfidf``, ``bamibert`` (dùng ``bert``) hoặc ``bamibert_<model>`` (cũng dùng ``bert``).
    """
    if method == "rule_based":
        return [rule_predict_text(t) for t in texts]
    if method == "tfidf":
        if tfidf is None:
            raise ValueError("Chưa nạp model TF-IDF")
        return [r["labels"] for r in tfidf_predict(tfidf, texts)]
    if method == "bamibert" or method.startswith("bamibert_"):
        if bert is None:
            raise ValueError("Chưa nạp model BamiBERT")
        return [r["labels"] for r in bert.predict(texts)]
    raise ValueError(f"method không hợp lệ: {method!r}")


def aspect_summary(label_rows: list[dict[str, str]]) -> list[dict]:
    """Báo cáo mức hệ thống: mỗi khía cạnh số lần khen/chê/trung tính và tỷ lệ khen/chê."""
    rows = []
    n = len(label_rows)
    for a in ASPECTS:
        counts = {s: 0 for s in SENTIMENT_VI}
        for r in label_rows:
            v = r.get(a, NONE)
            if v in counts:
                counts[v] += 1
        mentioned = sum(counts.values())
        rows.append({
            "aspect": a,
            "aspect_vi": ASPECT_VI[a],
            "mentioned": mentioned,
            "mention_rate": round(mentioned / n, 4) if n else 0.0,
            **counts,
            "positive_rate": round(counts["positive"] / mentioned, 4) if mentioned else 0.0,
            "negative_rate": round(counts["negative"] / mentioned, 4) if mentioned else 0.0,
        })
    return rows
