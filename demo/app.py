"""Demo Streamlit: ABSA cho bình luận điện thoại tiếng Việt (UIT-ViSFD).

Trình diễn phần của A (tiền xử lý, rule-based, dữ liệu), B (TF-IDF + LR) và C (BamiBERT BiLSTM/M1/M3/M6).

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
    load_all_bamibert,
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
EXAMPLES = [
    "Máy chạy mượt, pin trâu nhưng camera chụp đêm tệ, giá hơi chát",
    "Mới mua đc 2 tuần mà máy nóng quá, chơi game lag kinh khủng. Nv bán hàng thì nhiệt tình",
    "Màn hình đẹp, thiết kế sang, bộ nhớ 128gb xài thoải mái. Rất hài lòng với sp",
    "pin tụt nhanh lắm, sạc thì lâu, ko đáng tiền",
]


# ---------------------------------------------------------------------------
# Nạp model (cache, chỉ nạp một lần cho mỗi cấu hình)
# ---------------------------------------------------------------------------
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


@st.cache_resource(show_spinner="Đang nạp các model BamiBERT (C)...")
def get_c_models(cache_key: tuple):
    # cache_key đổi khi C train lại (best_model.pt đổi) -> tự nạp lại.
    # Đã có checkpoint local nào thì chỉ dùng local (không chờ mạng); chưa có cái nào thì tải từ HF Hub.
    return load_all_bamibert(source="local" if any(cache_key) else "hub")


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

Mọi phương pháp dùng chung bước tiền xử lý của A và được chấm bằng cùng `evaluate.py`.
"""


def load_models():
    """Tự nạp mọi model có sẵn, không cần chọn: M1, M3, M6, BiLSTM (C) và TF-IDF (B).

    C: dùng models/<run>/best_model.pt; chưa có checkpoint local nào thì tải từ HF Hub (configs/paths.yaml).
    """
    status: list[tuple[str, bool, str]] = []
    key = tuple(_mtime(local_checkpoint_path(m)) for m in BAMIBERT_MODELS)
    berts, errors = get_c_models(key)
    for m in BAMIBERT_MODELS:
        if m in berts:
            score = berts[m].info.get("best_score")
            extra = f"val Joint F1 {score:.4f}" if isinstance(score, (int, float)) else ""
            status.append((f"{BAMIBERT_LABEL[m]} (C)", True, extra))
        else:
            err = errors.get(m, "")
            note = f"cần `{local_checkpoint_path(m).relative_to(REPO_ROOT)}`"
            if err and not err.startswith("FileNotFoundError"):
                note += f" ({err[:200]})"
            status.append((f"{BAMIBERT_LABEL[m]} (C)", False, note))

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
    return berts, tfidf, status


def show_status(status):
    missing = [s for s in status if not s[1]]
    title = "Trạng thái model" + (f" (thiếu {len(missing)})" if missing else ": đã nạp đủ")
    with st.expander(title, expanded=False):
        st.markdown("- ✅ **Rule-based (A)**: luôn chạy, không cần model")
        for name, ok, note in status:
            st.markdown(f"- {'✅' if ok else '⚠️'} **{name}**" + (f": {note}" if note else ""))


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
    st.subheader("Phân tích một bình luận")
    if "comment" not in st.session_state:
        st.session_state["comment"] = EXAMPLES[0]
    cols = st.columns(len(EXAMPLES))
    for i, (c, ex) in enumerate(zip(cols, EXAMPLES)):
        if c.button(f"Ví dụ {i + 1}", use_container_width=True, help=ex):
            st.session_state["comment"] = ex
    text = st.text_area("Bình luận", key="comment", height=100)
    if not text.strip():
        st.info("Nhập một bình luận để phân tích.")
        return

    res = analyze(text, tfidf=tfidf, berts=berts)

    st.markdown("**Bước 1. Tiền xử lý (A):** chuẩn hóa teencode, Unicode, chữ kéo dài")
    c1, c2 = st.columns(2)
    c1.caption("Văn bản gốc")
    c1.code(res["text"], language=None, wrap_lines=True)
    c2.caption("Sau tiền xử lý (`text_norm`)")
    c2.code(res["text_norm"], language=None, wrap_lines=True)

    st.markdown("**Bước 2. Dự đoán (khía cạnh, cảm xúc) của mọi phương pháp**")
    methods = res["methods"]
    columns: list[tuple[str, str]] = [("Rule-based (A)", "rule_based")]
    if "tfidf" in methods:
        columns.append(("TF-IDF (B)", "tfidf"))
    for m in BAMIBERT_MODELS:
        if f"bamibert_{m}" in methods:
            columns.append((f"{BAMIBERT_LABEL[m]} (C)", f"bamibert_{m}"))
    m6 = methods.get("bamibert_m6")

    rows = []
    for a in ASPECTS:
        row = {"Khía cạnh": ASPECT_VI[a]}
        for title, key in columns:
            row[title] = _cell(methods[key]["labels"], methods[key].get("probs"), a)
        if m6 and m6.get("evidence"):
            row["Từ bằng chứng (M6)"] = ", ".join(m6["evidence"].get(a, []))
        rows.append(row)
    df = pd.DataFrame(rows)
    label_cols = [t for t, _ in columns]
    hide_none = st.toggle("Chỉ hiện khía cạnh được nhắc", value=True)
    if hide_none:
        df = df[(df[label_cols] != SENT_BADGE[NONE]).any(axis=1)]
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("Số sau nhãn là độ tin cậy của model (rule-based không có). Ô “–” là model cho rằng khía cạnh không được nhắc.")

    lat = " · ".join(f"{title.split(' (')[0]} {methods[key]['latency_ms']} ms" for title, key in columns)
    st.caption(f"Độ trễ: {lat}")
    missing = (["TF-IDF (B)"] if "tfidf" not in methods else []) + [
        BAMIBERT_LABEL[m] for m in BAMIBERT_MODELS if f"bamibert_{m}" not in methods
    ]
    if missing:
        st.info(f"Chưa có: {', '.join(missing)}. Mở mục “Trạng thái model” ở đầu trang để biết cần file nào.")
    with st.expander("Các phương pháp là gì?"):
        st.markdown(MODEL_GUIDE)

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
    up = st.file_uploader("File CSV", type=["csv"])
    pasted = st.text_area("Hoặc dán bình luận (mỗi dòng một bình luận)", "\n".join(EXAMPLES), height=140)

    if up is not None:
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
    for m, b in berts.items():
        options[f"{BAMIBERT_LABEL[m]} (C)"] = ("bamibert", b)
    method_label = st.radio("Phương pháp", list(options), horizontal=True, index=len(options) - 1)
    method, bert = options[method_label]

    if st.button(f"Phân tích {len(texts)} bình luận", type="primary"):
        with st.spinner("Đang dự đoán..."):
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


@st.cache_data(show_spinner=False)
def score_predictions(gold_path: str, pred_paths: tuple[str, ...]):
    import evaluate

    overall, per_aspect = [], []
    for p in pred_paths:
        name = Path(p).stem.removeprefix("pred_").removesuffix("_val")
        try:
            gold, pred = evaluate.load(gold_path, p)
            m = evaluate.compute_metrics(gold, pred)
        except Exception as exc:  # noqa: BLE001
            overall.append({"model": name, "lỗi": str(exc)})
            continue
        overall.append({"model": name, **m["overall"]})
        pa = m["per_aspect"][["aspect", "support", "joint_f1"]].copy()
        pa["model"] = name
        per_aspect.append(pa)
    return pd.DataFrame(overall), (pd.concat(per_aspect) if per_aspect else pd.DataFrame())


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
    cols = ["model", "joint_micro_f1", "joint_macro_f1", "aspect_micro_f1", "sentiment_acc", "sentiment_macro_f1"]
    show = overall[cols].sort_values("joint_micro_f1", ascending=False)
    show.columns = ["Model", "Joint F1 micro", "Joint F1 macro", "Aspect F1 micro", "Sentiment acc", "Sentiment macro-F1"]
    st.dataframe(show.style.format(precision=4).highlight_max(subset=show.columns[1:], color="#c8e6c9"),
                 hide_index=True, use_container_width=True)

    if not per_aspect.empty:
        pivot = per_aspect.pivot(index="aspect", columns="model", values="joint_f1").loc[ASPECTS, show["Model"]]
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
    g, p = evaluate.load(str(gold_val), path)
    errors = evaluate.build_errors(g, p)
    kinds = st.multiselect("Loại lỗi", sorted(errors["error_type"].unique()), default=sorted(errors["error_type"].unique()))
    errors = errors[errors["error_type"].isin(kinds)]
    st.caption(f"{len(errors)} ô sai")
    st.dataframe(errors.head(500), hide_index=True, use_container_width=True, height=280)


def main():
    st.title("📱 ABSA cho bình luận điện thoại tiếng Việt")
    st.caption("UIT-ViSFD · 10 khía cạnh · tiền xử lý + rule-based (A) · TF-IDF + LR (B) · BamiBERT BiLSTM/M1/M3/M6 (C)")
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
