"""Demo Streamlit: ABSA cho bình luận điện thoại tiếng Việt (UIT-ViSFD).

Trình diễn phần của A (tiền xử lý, rule-based, dữ liệu), B (TF-IDF + LR), C (BamiBERT BiLSTM/M1/M3/M6)
và D (LLM zero-shot).

Chạy từ gốc repo:
    streamlit run demo/app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.api.inference import (
    BAMIBERT_LABEL,
    BAMIBERT_MODELS,
    analyze,
    aspect_summary,
    default_tfidf_path,
    find_local_checkpoints,
    llm_predict_text,
    llm_status,
    load_all_bamibert,
    load_prediction_lookup,
    lookup_labels,
    load_tfidf,
    local_checkpoint_path,
    predict_many,
)
from src.common.config import get_path
from src.common.labels import ASPECTS, ASPECT_VI, NONE, SENTIMENT_VI

st.set_page_config(page_title="ABSA bình luận điện thoại", page_icon="📱", layout="wide",
                   initial_sidebar_state="collapsed")

SENT_COLORS = {"tích cực": "#2e7d32", "tiêu cực": "#c62828", "trung tính": "#9e9e9e"}
SENT_BADGE = {"positive": "🟢 tích cực", "negative": "🔴 tiêu cực", "neutral": "⚪ trung tính", NONE: "–"}
# EXAMPLES = [
#     "Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ, giá hơi chát",
#     "Mới mua đc 2 tuần mà máy nóng quá, chơi game lag kinh khủng. Nv bán hàng thì nhiệt tình",
#     "Màn hình đẹp, thiết kế sang, bộ nhớ 128gb xài thoải mái. Rất hài lòng với sp",
#     "pin tụt nhanh lắm, sạc thì lâu, ko đáng tiền",
# ]


# ---------------------------------------------------------------------------
# Nạp model (cache, chỉ nạp một lần cho mỗi cấu hình)
# ---------------------------------------------------------------------------
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


@st.cache_resource(show_spinner="Đang nạp các model BamiBERT (C)...")
def get_c_models(cache_key: tuple):
    # cache_key = các file best_model.pt tìm thấy + thời điểm sửa: C train lại / thêm file -> tự nạp lại.
    # Model có file trên máy thì dùng file đó; model chưa có thì thử tải từ HF Hub (nếu cấu hình hf_model_repo).
    return load_all_bamibert(source="auto")


@st.cache_data(show_spinner=False)
def get_lookup(cache_key: tuple) -> dict:
    # cache_key = thời điểm sửa gold_val + các file predictions -> sinh lại file thì tự đọc lại
    return load_prediction_lookup("val")


def lookup() -> dict:
    files = [get_path("processed_dir") / "gold_val.csv", *sorted(get_path("predictions_dir").glob("pred_*_val.csv"))]
    return get_lookup(tuple((str(f), _mtime(f)) for f in files))


@st.cache_data(show_spinner=False, max_entries=500)
def ask_llm(text: str, prompt_hash: str) -> dict:
    # Cache theo bình luận + nội dung prompt: hỏi lại cùng câu không tốn thêm lượt gọi API
    return llm_predict_text(text)


def _prompt_hash() -> str:
    import hashlib

    from src.llm.predict import load_prompt

    return hashlib.sha1(load_prompt("zeroshot").encode("utf-8")).hexdigest()[:8]


LLM_TITLE = "LLM zero-shot (D)"
LLM_BATCH_MAX = 20


@st.cache_resource(show_spinner="Đang nạp TF-IDF (B)...")
def get_tfidf(path: str, mtime: float):  # mtime: train lại thì tự nạp lại
    return load_tfidf(path)


MODEL_GUIDE = """
| Phương pháp | Người làm | Ý tưởng |
|---|---|---|
| **Rule-based** | A | Từ điển từ khóa khía cạnh + từ cảm xúc + xử lý phủ định. Không cần huấn luyện. |
| **TF-IDF + LR** | B | Đổi câu thành vector đếm từ/cụm từ (TF-IDF, n-gram 1–3), mỗi khía cạnh một Logistic Regression 4 lớp. Cấu hình `combo_prep`. |
| **BiLSTM** | C | Mô hình học sâu cơ bản, học từ đầu (không dùng BamiBERT): LSTM hai chiều + attention. |
| **M1** | C | BamiBERT đọc cả câu, lấy vector `[CLS]` rồi một lớp tuyến tính đoán 10 khía cạnh × 4 nhãn. |
| **M3** | C | BamiBERT + mỗi khía cạnh một "câu hỏi" riêng, tìm phần câu liên quan đến khía cạnh đó (cross-attention). |
| **M6** | C | Như M3 nhưng chấm cảm xúc từng từ rồi cộng theo trọng số (Weighted MIL), nên chỉ ra được **từ bằng chứng**. |
| **LLM zero-shot** | D | Gửi bình luận cho Gemini kèm prompt mô tả 10 khía cạnh và 4 nhãn (`src/llm/prompts/zeroshot.txt`), **không có ví dụ, không huấn luyện**. Model trả JSON, ta đọc ra nhãn. |

Mọi phương pháp dùng chung bước tiền xử lý của A và được chấm bằng cùng `evaluate.py`.
"""


def load_models():
    """Tự nạp mọi model có sẵn, không cần chọn: M1, M3, M6, BiLSTM (C) và TF-IDF (B).

    C: tìm best_model.pt trên máy (models/bamibert_<m>/ hoặc bất kỳ thư mục nào trong repo),
    chưa có thì thử tải từ HF Hub (configs/paths.yaml).
    """
    status: list[tuple[str, bool, str]] = []
    import hashlib
    import os

    from dotenv import load_dotenv

    from src.common.config import get_setting

    load_dotenv(REPO_ROOT / ".env", override=True)  # vừa sửa .env thì không cần khởi động lại
    found = find_local_checkpoints()
    hub = (get_setting("hf_model_repo"), get_setting("hf_model_revision"),
           hashlib.sha256(os.environ.get("HF_TOKEN", "").encode()).hexdigest()[:8])
    key = tuple(sorted((m, str(p), _mtime(p)) for m, p in found.items())) + (hub, st.session_state.get("retry", 0))
    berts, errors = get_c_models(key)
    for m in BAMIBERT_MODELS:
        name = f"{BAMIBERT_LABEL[m]} (C)"
        if m in berts:
            score = berts[m].info.get("best_score")
            src = Path(berts[m].source)
            where = f"`{src.relative_to(REPO_ROOT)}`" if src.is_absolute() and REPO_ROOT in src.parents else f"`{src}`"
            extra = f" · val Joint F1 {score:.4f}" if isinstance(score, (int, float)) else ""
            status.append((name, True, where + extra))
        else:
            std = local_checkpoint_path(m).relative_to(REPO_ROOT)
            status.append((name, False, f"{errors.get(m, 'chưa có model')}. Đặt file của C vào `{std}`"))

    tfidf = None
    tf_path = default_tfidf_path()
    if tf_path.is_file():
        try:
            tfidf = get_tfidf(str(tf_path), _mtime(tf_path))
            status.append(("TF-IDF (B)", True, getattr(tfidf, "config_name", "combo_prep")))
        except Exception as exc:  # noqa: BLE001
            status.append(("TF-IDF (B)", False, f"{type(exc).__name__}: {exc}"))
    else:
        status.append(("TF-IDF (B)", False,
                       "cần `models/tfidf/model_tfidf.joblib`, sinh bằng "
                       "`python -m src.tfidf.train --config combo_prep --split val --name tfidf`"))
    ok, note = llm_status()
    status.append((LLM_TITLE, ok, note + ("" if ok else " (vẫn xem được kết quả đã chạy sẵn trên 100 câu val)")))
    return berts, tfidf, status


def show_status(status):
    missing = [s for s in status if not s[1]]
    title = "Trạng thái model" + (f" (thiếu {len(missing)})" if missing else ": đã nạp đủ")
    with st.expander(title, expanded=False):
        if missing and st.button("🔄 Thử nạp lại model", help="Sau khi thêm file model hoặc sửa HF_TOKEN trong .env"):
            st.session_state["retry"] = st.session_state.get("retry", 0) + 1
            st.rerun()
        st.markdown("- ✅ **Rule-based (A)**: luôn chạy, không cần model")
        for name, ok, note in status:
            st.markdown(f"- {'✅' if ok else '⚠️'} **{name}**" + (f": {note}" if note else ""))
        st.caption(
            "Bảng điểm M1/M3/M6/BiLSTM ở tab “Dữ liệu & đánh giá” đọc từ file `predictions/pred_*_val.csv` "
            "nên luôn hiện; còn dự đoán trực tiếp từng bình luận thì cần file `best_model.pt` của C."
        )


# ---------------------------------------------------------------------------
# Tab 1: một bình luận
# ---------------------------------------------------------------------------
def _cell(labels: dict, probs: dict | None, aspect: str) -> str:
    lab = labels[aspect]
    text = SENT_BADGE[lab]
    p = (probs or {}).get(aspect, {}).get(lab)
    if lab != NONE and p is not None:
        text += f" · {p:.2f}"
    return text


def tab_single(berts, tfidf):
#     st.subheader("Phân tích một bình luận")
#     if "comment" not in st.session_state:
#         st.session_state["comment"] = EXAMPLES[0]
    lk = lookup()
#     cols = st.columns(len(EXAMPLES) + (1 if lk else 0))
#     for i, (c, ex) in enumerate(zip(cols, EXAMPLES)):
#         if c.button(f"Ví dụ {i + 1}", use_container_width=True, help=ex):
#             st.session_state["comment"] = ex
#     if lk and cols[-1].button("🎲 Bình luận từ tập val", use_container_width=True,
#                               help="Lấy ngẫu nhiên một bình luận thật trong tập val (có nhãn gold)"):
#         import random

#         st.session_state["comment"] = random.choice(lk["texts"])
    text = st.text_area("Bình luận", key="comment", height=100,
                            placeholder="Nhập bình luận, ví dụ: Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ")
    if not text.strip():
        st.info("Nhập một bình luận để phân tích.")
        return

    res = analyze(text, tfidf=tfidf, berts=berts)
    # Model chưa có checkpoint trên máy: lấy kết quả C/B đã chạy sẵn trong predictions/pred_*_val.csv
    from_file = set()
    for key in ["tfidf", *(f"bamibert_{m}" for m in BAMIBERT_MODELS)]:
        if key not in res["methods"]:
            labels = lookup_labels(lk, key, text)
            if labels is not None:
                res["methods"][key] = {"labels": labels, "source": "predictions/*_val.csv", "latency_ms": None}
                from_file.add(key)
    gold = (lk.get("gold") or {}).get(" ".join(text.split()).lower()) if lk else None

    # LLM (D): tự hỏi Gemini cho mỗi bình luận mới (kết quả được lưu, hỏi lại cùng câu không tốn lượt gọi API).
    # Bình luận thuộc 100 câu val đã chạy sẵn thì lấy luôn từ predictions/pred_llm_zeroshot_val.csv.
    llm_ok, llm_note = llm_status()
    llm_file = lookup_labels(lk, "llm_zeroshot", text) if lk else None
    llm_error = None
    if llm_file is not None:
        res["methods"]["llm_zeroshot"] = {"labels": llm_file, "source": "predictions/pred_llm_zeroshot_val.csv",
                                          "latency_ms": None}
        from_file.add("llm_zeroshot")
    elif llm_ok:
        with st.spinner("Đang hỏi LLM zero-shot (Gemini)..."):
            try:
                res["methods"]["llm_zeroshot"] = ask_llm(text, _prompt_hash())
            except Exception as exc:  # noqa: BLE001
                llm_error = f"{type(exc).__name__}: {str(exc)[:300]}"

    st.markdown("**Bước 1. Tiền xử lý (A):** chuẩn hóa teencode, Unicode, chữ kéo dài")
    c1, c2 = st.columns(2)
    c1.caption("Văn bản gốc")
    c1.code(res["text"], language=None, wrap_lines=True)
    c2.caption("Sau tiền xử lý (`text_norm`)")
    c2.code(res["text_norm"], language=None, wrap_lines=True)

    st.markdown("**Bước 2. Dự đoán (khía cạnh, cảm xúc) của mọi phương pháp**")
    methods = res["methods"]
    star = lambda k: "*" if k in from_file else ""  # noqa: E731
    columns: list[tuple[str, str]] = [("Rule-based (A)", "rule_based")]
    if "tfidf" in methods:
        columns.append((f"TF-IDF (B){star('tfidf')}", "tfidf"))
    for m in BAMIBERT_MODELS:
        k = f"bamibert_{m}"
        if k in methods:
            columns.append((f"{BAMIBERT_LABEL[m]} (C){star(k)}", k))
    if "llm_zeroshot" in methods:
        columns.append((f"{LLM_TITLE}{star('llm_zeroshot')}", "llm_zeroshot"))
#     m6 = methods.get("bamibert_m6")

    rows = []
    for a in ASPECTS:
        row = {"Khía cạnh": ASPECT_VI[a]}
        if gold:
            row["Nhãn thật (gold)"] = SENT_BADGE[gold[a]]
        for title, key in columns:
            row[title] = _cell(methods[key]["labels"], methods[key].get("probs"), a)
#         if m6 and m6.get("evidence"):
#             row["Từ bằng chứng (M6)"] = ", ".join(m6["evidence"].get(a, []))
        rows.append(row)
    df = pd.DataFrame(rows)
    label_cols = [t for t, _ in columns] + (["Nhãn thật (gold)"] if gold else [])
    hide_none = st.toggle("Chỉ hiện khía cạnh được nhắc", value=True)
    if hide_none:
        df = df[(df[label_cols] != SENT_BADGE[NONE]).any(axis=1)]
    st.dataframe(df, hide_index=True, use_container_width=True)
    notes = ["Số sau nhãn là độ tin cậy của model (rule-based không có). Ô “–” là model cho rằng khía cạnh không được nhắc."]
    if from_file:
        notes.append("Cột có dấu * lấy từ kết quả đã chạy sẵn trên tập val (`predictions/pred_*_val.csv`), "
                     "vì máy chưa có checkpoint để chạy trực tiếp.")
    st.caption(" ".join(notes))

    lat = " · ".join(f"{title.split(' (')[0]} {methods[key]['latency_ms']} ms"
                     for title, key in columns if methods[key].get("latency_ms") is not None)
    st.caption(f"Độ trễ: {lat}")
    missing = (["TF-IDF (B)"] if "tfidf" not in methods else []) + [
        BAMIBERT_LABEL[m] for m in BAMIBERT_MODELS if f"bamibert_{m}" not in methods
    ]
    if llm_error:
        st.warning(f"Gọi LLM lỗi nên chưa có cột LLM: {llm_error}")
    elif not llm_ok and "llm_zeroshot" not in methods:
        st.caption(f"Chưa có cột LLM zero-shot: {llm_note}.")
    if missing:
#         hint = (" Bấm “🎲 Bình luận từ tập val” để xem kết quả M1/M3/M6 đã chạy sẵn, hoặc mở “Trạng thái model” để biết cần file nào."
#                 if lk else " Mở mục “Trạng thái model” ở đầu trang để biết cần file nào.")
        st.info(f"Chưa có kết quả {', '.join(missing)} cho bình luận này.{hint}")
    with st.expander("Các phương pháp là gì?"):
        st.markdown(MODEL_GUIDE)

    llm_res = methods.get("llm_zeroshot")
    if llm_res and llm_res.get("raw") is not None:
        with st.expander(f"Câu trả lời thô của LLM ({llm_res.get('model', '')})"):
            st.code(llm_res["raw"], language="json", wrap_lines=True)
            for w in llm_res.get("warnings", []):
                st.warning(w)

    with st.expander("JSON trả về (giống API `/predict`)"):
        st.json(res)


# ---------------------------------------------------------------------------
# Tab 2: nhiều bình luận -> báo cáo khen/chê theo khía cạnh
# ---------------------------------------------------------------------------
def summary_chart(summary: list[dict]):
    long = []
    for r in summary:
        for s, vi in SENTIMENT_VI.items():
            long.append({"Khía cạnh": r["aspect_vi"], "Cảm xúc": vi, "Số bình luận": r[s]})
    data = pd.DataFrame(long)
    order = [r["aspect_vi"] for r in sorted(summary, key=lambda r: -r["mentioned"])]
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            y=alt.Y("Khía cạnh:N", sort=order, title=None),
            x=alt.X("Số bình luận:Q", stack="normalize", title="Tỷ lệ", axis=alt.Axis(format="%")),
            color=alt.Color("Cảm xúc:N", scale=alt.Scale(domain=list(SENT_COLORS), range=list(SENT_COLORS.values()))),
            tooltip=["Khía cạnh", "Cảm xúc", "Số bình luận"],
        )
        .properties(height=320)
    )


def tab_batch(berts, tfidf):
    st.subheader("Báo cáo khen/chê theo khía cạnh cho nhiều bình luận")
    st.caption("Tải file CSV có cột `text`, hoặc dán mỗi dòng một bình luận.")
    lk = lookup()
    up = st.file_uploader("File CSV", type=["csv"])
    use_val = bool(lk) and st.toggle(f"Dùng toàn bộ tập val ({len(lk['texts']) if lk else 0} bình luận, có sẵn kết quả M1/M3/M6)",
                                     value=bool(lk) and not berts)
    st.caption(f"LLM zero-shot chỉ chạy trực tiếp khi có tối đa {LLM_BATCH_MAX} bình luận (mỗi câu vài giây). "
               "Kết quả LLM trên 100 câu val lấy từ file đã chạy sẵn.")
    pasted = "" if use_val else st.text_area("Hoặc dán bình luận (mỗi dòng một bình luận)", height=140)

    if use_val:
        texts = lk["texts"]
    elif up is not None:
        df = pd.read_csv(up, dtype=str, keep_default_na=False)
        if "text" not in df.columns:
            st.error("File CSV phải có cột `text`.")
            return
        texts = df["text"].tolist()
    else:
        texts = [t.strip() for t in pasted.splitlines() if t.strip()]
    if not texts:
        return

    options = {"Rule-based (A)": ("rule_based", None)}
    if tfidf is not None:
        options["TF-IDF (B)"] = ("tfidf", None)
    for m in BAMIBERT_MODELS:
        if m in berts:
            options[f"{BAMIBERT_LABEL[m]} (C)"] = ("bamibert", berts[m])
        elif lk and all(lookup_labels(lk, f"bamibert_{m}", t) is not None for t in texts):
            options[f"{BAMIBERT_LABEL[m]} (C)*"] = ("file", f"bamibert_{m}")
    if tfidf is None and lk and all(lookup_labels(lk, "tfidf", t) is not None for t in texts):
        options["TF-IDF (B)*"] = ("file", "tfidf")
    if lk and all(lookup_labels(lk, "llm_zeroshot", t) is not None for t in texts):
        options[f"{LLM_TITLE}*"] = ("file", "llm_zeroshot")
    elif llm_status()[0] and len(texts) <= LLM_BATCH_MAX:
        options[LLM_TITLE] = ("llm", None)
    method_label = st.radio("Phương pháp", list(options), horizontal=True, index=len(options) - 1)
    method, bert = options[method_label]

    if st.button(f"Phân tích {len(texts)} bình luận", type="primary"):
        with st.spinner("Đang dự đoán..."):
            if method == "file":
                rows = [lookup_labels(lk, bert, t) for t in texts]
            elif method == "llm":
                rows, bar = [], st.progress(0.0, text="Đang hỏi LLM...")
                try:
                    for i, t in enumerate(texts, 1):
                        rows.append(ask_llm(t, _prompt_hash())["labels"])
                        bar.progress(i / len(texts), text=f"Đang hỏi LLM... {i}/{len(texts)}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Gọi LLM lỗi ở câu {len(rows) + 1}: {type(exc).__name__}: {str(exc)[:300]}")
                    return
            else:
                rows = predict_many(texts, method=method, bert=bert, tfidf=tfidf)
        st.session_state["batch"] = (texts, rows, method_label)

    if "batch" not in st.session_state:
        return
    texts, rows, used = st.session_state["batch"]
    summary = aspect_summary(rows)
    st.markdown(f"**Kết quả ({used}, {len(texts)} bình luận)**")
    left, right = st.columns([3, 2])
    left.altair_chart(summary_chart(summary), use_container_width=True)
    table = pd.DataFrame(summary)[["aspect_vi", "mentioned", "positive", "negative", "neutral", "positive_rate", "negative_rate"]]
    table.columns = ["Khía cạnh", "Số lần nhắc", "Khen", "Chê", "Trung tính", "% khen", "% chê"]
    right.dataframe(
        table.sort_values("Số lần nhắc", ascending=False),
        hide_index=True,
        use_container_width=True,
        column_config={c: st.column_config.NumberColumn(format="percent") for c in ["% khen", "% chê"]},
    )

    detail = pd.DataFrame(rows)[ASPECTS]
    detail.insert(0, "text", texts)
    st.dataframe(detail.rename(columns=ASPECT_VI), hide_index=True, use_container_width=True, height=260)
    buf = io.StringIO()
    detail.to_csv(buf, index=False)
    st.download_button("Tải kết quả CSV", buf.getvalue().encode("utf-8-sig"), "absa_predictions.csv", "text/csv")


# ---------------------------------------------------------------------------
# Tab 3: dữ liệu (A) + so sánh mô hình trên val bằng evaluate.py
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_gold_cached(path: str) -> pd.DataFrame:
    from src.common.io import read_gold

    return read_gold(path)


def load_aligned(gold_path: str, pred_path: str, ids: tuple[str, ...] | None = None):
    """Ghép gold + pred. File chỉ chạy trên một tập con (vd. LLM 100 câu) thì chấm trên đúng tập con đó."""
    import evaluate
    from src.common.io import read_gold, read_pred

    gold, pred = read_gold(gold_path), read_pred(pred_path)
    if ids is None and len(set(pred["id"])) < len(gold):
        ids = tuple(pred["id"])
    return evaluate.align(gold, pred, list(ids) if ids is not None else None)


@st.cache_data(show_spinner=False)
def score_predictions(gold_path: str, pred_paths: tuple[str, ...], ids: tuple[str, ...] | None = None):
    import evaluate

    overall, per_aspect = [], []
    for p in pred_paths:
        name = Path(p).stem.removeprefix("pred_").removesuffix("_val")
        try:
            gold, pred = load_aligned(gold_path, p, ids)
            m = evaluate.compute_metrics(gold, pred)
        except Exception as exc:  # noqa: BLE001
            overall.append({"model": name, "lỗi": str(exc)})
            continue
        overall.append({"model": name, "n": len(gold), **m["overall"]})
        pa = m["per_aspect"][["aspect", "support", "joint_f1"]].copy()
        pa["model"] = name
        per_aspect.append(pa)
    return pd.DataFrame(overall), (pd.concat(per_aspect) if per_aspect else pd.DataFrame())


def _score_table(overall: pd.DataFrame) -> pd.DataFrame:
    cols = ["model", "n", "joint_micro_f1", "joint_macro_f1", "aspect_micro_f1", "sentiment_acc", "sentiment_macro_f1"]
    show = overall[cols].sort_values("joint_micro_f1", ascending=False)
    show.columns = ["Model", "Số câu", "Joint F1 micro", "Joint F1 macro", "Aspect F1 micro", "Sentiment acc",
                    "Sentiment macro-F1"]
    return show


def tab_data_eval():
    processed = get_path("processed_dir")
    gold_val = processed / "gold_val.csv"
    gold_train = processed / "gold_train.csv"
    if not gold_val.exists():
        st.warning(
            "Chưa có dữ liệu gold. Chạy từ gốc repo:\n\n"
            "```bash\npython scripts/download_data.py\npython -m src.preprocessing\n```"
        )
        return

    st.subheader("Dữ liệu UIT-ViSFD (A)")
    splits = {"train": gold_train, "val": gold_val}
    split = st.radio("Tập", [s for s, p in splits.items() if p.exists()], horizontal=True)
    gold = load_gold_cached(str(splits[split]))
    c1, c2 = st.columns([3, 2])
    c1.altair_chart(summary_chart(aspect_summary(gold[ASPECTS].to_dict("records"))), use_container_width=True)
    c2.metric("Số bình luận", f"{len(gold):,}")
    c2.metric("Số khía cạnh trung bình / bình luận", f"{(gold[ASPECTS] != NONE).sum(axis=1).mean():.2f}")
    if "n_star" in gold:
        stars = pd.to_numeric(gold["n_star"], errors="coerce").value_counts().sort_index()
        c2.bar_chart(stars, height=160, x_label="Số sao", y_label="Bình luận")

    st.divider()
    st.subheader("So sánh mô hình trên tập val (chấm bằng `evaluate.py`)")
    preds = tuple(sorted(str(p) for p in get_path("predictions_dir").glob("pred_*_val.csv")))
    if not preds:
        st.info("Chưa có file `predictions/pred_*_val.csv`.")
        return
    overall, per_aspect = score_predictions(str(gold_val), preds)
    if "lỗi" in overall:
        bad = overall[overall["lỗi"].notna()]
        for _, r in bad.iterrows():
            st.warning(f"`{r['model']}`: {r['lỗi']}")
        overall = overall[overall["lỗi"].isna()].drop(columns="lỗi")
    if overall.empty:
        return
    show = _score_table(overall)
    st.dataframe(show.style.format(precision=4).highlight_max(subset=show.columns[2:], color="#c8e6c9"),
                 hide_index=True, use_container_width=True)
    if (show["Số câu"] < len(load_gold_cached(str(gold_val)))).any():
        st.caption("Model chỉ chạy trên tập con (vd. LLM 100 câu) được chấm trên đúng tập con đó, nên chưa so trực tiếp "
                   "được với dòng khác. Xem bảng so sánh trên cùng tập con ngay dưới.")

    subset_file = get_path("splits_dir") / "llm_subset_val_ids.txt"
    if subset_file.exists():
        ids = tuple(line.strip() for line in subset_file.read_text(encoding="utf-8").splitlines() if line.strip())
        sub, _ = score_predictions(str(gold_val), preds, ids)
        if "lỗi" in sub:
            sub = sub[sub["lỗi"].isna()].drop(columns="lỗi")
        if not sub.empty and "llm_zeroshot" in set(sub["model"]):
            st.markdown(f"**So sánh công bằng với LLM: mọi model trên cùng {len(ids)} câu của tập con LLM** "
                        "(`data/splits/llm_subset_val_ids.txt`)")
            t = _score_table(sub)
            st.dataframe(t.style.format(precision=4).highlight_max(subset=t.columns[2:], color="#c8e6c9"),
                         hide_index=True, use_container_width=True)

    if not per_aspect.empty:
        full = show[show["Số câu"] == show["Số câu"].max()]["Model"].tolist()  # bỏ model chỉ chạy tập con
        per_aspect = per_aspect[per_aspect["model"].isin(full)]
        pivot = per_aspect.pivot(index="aspect", columns="model", values="joint_f1").loc[ASPECTS, full]
        support = per_aspect.drop_duplicates("aspect").set_index("aspect")["support"]
        pivot.insert(0, "Số mẫu", support.loc[ASPECTS])
        pivot.index = [ASPECT_VI[a] for a in ASPECTS]
        st.markdown("**Joint F1 theo khía cạnh**")
        st.dataframe(
            pivot.style.format("{:.3f}", subset=pivot.columns[1:]).background_gradient(
                cmap="RdYlGn", vmin=0, vmax=1, subset=pivot.columns[1:]
            ),
            use_container_width=True,
        )

    st.markdown("**Xem lỗi của một model** (`errors_<name>.csv`)")
    import evaluate

    model_names = show["Model"].tolist()
    pick = st.selectbox("Model", model_names)
    path = next(p for p in preds if Path(p).stem.removeprefix("pred_").removesuffix("_val") == pick)
    g, p = load_aligned(str(gold_val), path)
    errors = evaluate.build_errors(g, p)
    kinds = st.multiselect("Loại lỗi", sorted(errors["error_type"].unique()), default=sorted(errors["error_type"].unique()))
    errors = errors[errors["error_type"].isin(kinds)]
    st.caption(f"{len(errors)} ô sai")
    st.dataframe(errors.head(500), hide_index=True, use_container_width=True, height=280)


def main():
    st.title("📱 ABSA cho bình luận điện thoại tiếng Việt")
    st.caption("UIT-ViSFD · 10 khía cạnh · tiền xử lý + rule-based (A) · TF-IDF + LR (B) · "
               "BamiBERT BiLSTM/M1/M3/M6 (C) · LLM zero-shot (D)")
    berts, tfidf, status = load_models()
    show_status(status)
    t1, t2, t3 = st.tabs(["Một bình luận", "Nhiều bình luận", "Dữ liệu & đánh giá"])
    with t1:
        tab_single(berts, tfidf)
    with t2:
        tab_batch(berts, tfidf)
    with t3:
        tab_data_eval()


main()
