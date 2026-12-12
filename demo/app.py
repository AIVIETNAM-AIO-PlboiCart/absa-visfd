"""Streamlit demo: user nhập bình luận và nhận kết quả phân tích trực tiếp."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import streamlit as st

from src.api.inference import (
    BAMIBERT_LABEL,
    BAMIBERT_MODELS,
    analyze,
    default_tfidf_path,
    find_local_checkpoints,
    llm_predict_text,
    llm_status,
    load_all_bamibert,
    load_tfidf,
)
from src.common.labels import ASPECTS, ASPECT_VI, NONE

st.set_page_config(
    page_title="ABSA bình luận điện thoại",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SENT_BADGE = {
    "positive": "🟢 tích cực",
    "negative": "🔴 tiêu cực",
    "neutral": "⚪ trung tính",
    NONE: "–",
}


def _checkpoint_key() -> tuple[tuple[str, str, int], ...]:
    found = find_local_checkpoints()
    return tuple(
        (model, str(path), path.stat().st_mtime_ns)
        for model, path in sorted(found.items())
    )


@st.cache_resource(show_spinner="Đang nạp các model BamiBERT ...")
def get_c_models(cache_key: tuple):
    del cache_key
    return load_all_bamibert(source="auto")


@st.cache_resource(show_spinner="Đang nạp TF-IDF ...")
def get_tfidf(path: str, mtime_ns: int):
    del mtime_ns
    return load_tfidf(path)


@st.cache_data(show_spinner=False, max_entries=500)
def ask_llm(text: str, prompt_hash: str) -> dict:
    del prompt_hash
    return llm_predict_text(text, prompt="zeroshot", provider="gemini")


def _cell(labels: dict, probs: dict | None, aspect: str) -> str:
    sentiment = labels.get(aspect, NONE)
    badge = SENT_BADGE.get(sentiment, sentiment)
    if not probs or aspect not in probs:
        return badge
    confidence = max(probs[aspect].values()) * 100
    return f"{badge} ({confidence:.1f}%)"


def load_models():
    checkpoint_key = _checkpoint_key()
    berts, bert_errors = get_c_models(checkpoint_key)
    tfidf_path = default_tfidf_path()
    tfidf = None
    tfidf_error = None
    if tfidf_path.is_file():
        try:
            tfidf = get_tfidf(str(tfidf_path), tfidf_path.stat().st_mtime_ns)
        except Exception as exc:  # noqa: BLE001
            tfidf_error = str(exc)
    return berts, bert_errors, tfidf, tfidf_error


def show_status(
    berts: dict[str, object],
    bert_errors: dict[str, str],
    tfidf,
    tfidf_error: str | None,
) -> None:
    with st.expander("Trạng thái model", expanded=False):
        rows = []
        for model in BAMIBERT_MODELS:
            predictor = berts.get(model)
            if predictor is not None:
                source = (
                    "checkpoint local"
                    if Path(str(predictor.source)).is_file()
                    else "Hugging Face Hub"
                )
                status = "sẵn sàng"
            else:
                source = "chưa sẵn sàng"
                status = bert_errors.get(model, "chưa nạp")
            rows.append({
                "Model": BAMIBERT_LABEL[model],
                "Nguồn": source,
                "Trạng thái": status,
            })
        rows.append({
            "Model": "TF-IDF",
            "Nguồn": "model local" if tfidf is not None else "chưa sẵn sàng",
            "Trạng thái": "sẵn sàng" if tfidf is not None else (tfidf_error or "chưa có model_tfidf.joblib"),
        })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def show_result(result: dict) -> None:
    st.subheader("Kết quả phân tích")
    st.caption(f"Văn bản sau tiền xử lý: {result['text_norm']}")
    columns = ["Khía cạnh", "Rule-based", "TF-IDF"] + [BAMIBERT_LABEL[m] for m in BAMIBERT_MODELS] + ["LLM zero-shot"]
    method_columns = [("rule_based", "Rule-based"), ("tfidf", "TF-IDF")]
    method_columns += [(f"bamibert_{m}", BAMIBERT_LABEL[m]) for m in BAMIBERT_MODELS]
    method_columns.append(("llm_zeroshot", "LLM zero-shot"))
    methods = result.get("methods", {})
    table = []
    for aspect in ASPECTS:
        row = {"Khía cạnh": aspect}
        for key, title in method_columns:
            method = methods.get(key)
            row[title] = _cell(method["labels"], method.get("probs"), aspect) if method else "–"
        table.append(row)
    st.dataframe(pd.DataFrame(table, columns=columns), hide_index=True, use_container_width=True)

    for key, method in methods.items():
        pairs = method.get("pairs", [])
        if pairs:
            st.markdown(f"**{key}**: " + ", ".join(
                f"{pair['aspect_vi']} = {pair['sentiment_vi']}" for pair in pairs
            ))
        if method.get("evidence"):
            evidence = "; ".join(
                f"{aspect}: {', '.join(tokens)}" for aspect, tokens in method["evidence"].items()
            )
            st.caption(f"Evidence {key}: {evidence}")
        if method.get("raw"):
            with st.expander(f"Phản hồi thô từ {key}"):
                st.write(method["raw"])


def main() -> None:
    st.title("Phân tích cảm xúc theo khía cạnh")
    st.write("Nhập một bình luận tiếng Việt, bấm **Phân tích**, rồi xem dự đoán trực tiếp của các model.")

    try:
        berts, bert_errors, tfidf, tfidf_error = load_models()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Không thể nạp model: {type(exc).__name__}: {exc}")
        berts, bert_errors, tfidf, tfidf_error = {}, {m: str(exc) for m in BAMIBERT_MODELS}, None, str(exc)
    show_status(berts, bert_errors, tfidf, tfidf_error)

    with st.form("analysis_form"):
        text = st.text_area(
            "Bình luận",
            placeholder="Ví dụ: Máy chạy mượt nhưng pin tụt nhanh và camera chụp đêm chưa tốt.",
            height=140,
        )
        submitted = st.form_submit_button("Phân tích", type="primary", use_container_width=True)

    if submitted:
        if not text.strip():
            st.warning("Vui lòng nhập một bình luận trước khi phân tích.")
            return

        with st.spinner("Đang phân tích ..."):
            result = analyze(text, berts=berts, tfidf=tfidf)
        st.session_state["analysis_result"] = result

    # Streamlit chạy lại toàn bộ script khi bấm một nút bất kỳ. Vì vậy,
    # form_submit_button chỉ còn True ở lượt submit đầu tiên; các lượt bấm
    # nút LLM sau đó phải lấy lại kết quả từ session state.
    result = st.session_state.get("analysis_result")
    if result is None:
        st.info("Hãy nhập bình luận và bấm **Phân tích**.")
        return

    result_placeholder = st.empty()
    with result_placeholder.container():
        show_result(result)

    llm_ok, llm_note = llm_status("gemini")
    if llm_ok:
        if st.button("Phân tích thêm bằng LLM zero-shot"):
            prompt_hash = hashlib.sha1(b"zeroshot").hexdigest()[:12]
            with st.spinner("Đang gọi LLM ..."):
                try:
                    # Dùng đúng bình luận đã được submit, không dùng giá trị
                    # đang nằm trong form nhưng chưa được bấm Phân tích.
                    llm_result = ask_llm(result["text"], prompt_hash)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"LLM không trả kết quả: {type(exc).__name__}: {exc}")
                else:
                    result["methods"]["llm_zeroshot"] = llm_result
                    st.session_state["analysis_result"] = result
                    with result_placeholder.container():
                        show_result(result)
    else:
        st.caption(f"LLM zero-shot chưa bật: {llm_note}")


if __name__ == "__main__":
    main()
