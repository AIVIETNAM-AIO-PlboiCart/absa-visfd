"""Phân tích insight trên nhãn khía cạnh: khía cạnh nào kéo số sao xuống, review điểm cao có phàn nàn.

Chỉ chứa logic (pandas/sklearn), không vẽ. Notebook notebooks/insight.ipynb gọi các hàm này để vẽ.
Đầu vào là DataFrame có cột n_star + 10 cột khía cạnh (gold), hoặc pred đã ghép n_star từ gold.
Mặc định dùng gold train + val; KHÔNG dùng test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.common.config import get_path
from src.common.io import read_gold
from src.common.labels import ASPECTS, NONE, SENTIMENTS


def load_gold(splits=("train", "val")) -> pd.DataFrame:
    """Gộp các file gold_<split>.csv (mặc định train + val), n_star đổi sang số nguyên."""
    processed = get_path("processed_dir")
    df = pd.concat([read_gold(processed / f"gold_{s}.csv") for s in splits], ignore_index=True)
    return _int_star(df)


def _int_star(df: pd.DataFrame) -> pd.DataFrame:
    """read_gold đọc mọi cột dạng chuỗi -> ép n_star về int (không sửa df gốc)."""
    if pd.api.types.is_integer_dtype(df["n_star"]):
        return df
    return df.assign(n_star=pd.to_numeric(df["n_star"]).astype(int))


# ---------------------------------------------------------------- mức hệ thống

def aspect_report(df: pd.DataFrame) -> pd.DataFrame:
    """Mỗi khía cạnh một dòng: số lần nhắc, % review có nhắc, số và % khen/chê/trung tính.

    % khen/chê/trung tính tính TRONG các review có nhắc khía cạnh đó (cộng lại = 100).
    """
    rows = []
    for a in ASPECTS:
        col = df[a]
        mentioned = int((col != NONE).sum())
        row = {"aspect": a, "mentions": mentioned, "mention_pct": 100 * mentioned / len(df)}
        for s in SENTIMENTS:
            n = int((col == s).sum())
            row[s] = n
            row[f"{s}_pct"] = 100 * n / mentioned if mentioned else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mentions", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- khía cạnh nào kéo sao xuống

def star_by_aspect_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Sao trung bình theo khía cạnh × cảm xúc (+ số mẫu). delta_neg = mean(negative) − mean(none)."""
    df = _int_star(df)
    rows = []
    for a in ASPECTS:
        row = {"aspect": a}
        for s in SENTIMENTS + [NONE]:
            stars = df.loc[df[a] == s, "n_star"]
            row[s] = float(stars.mean()) if len(stars) else np.nan
            row[f"n_{s}"] = int(len(stars))
        row["delta_neg"] = row["negative"] - row[NONE]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("delta_neg").reset_index(drop=True)


def _design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """30 biến 0/1 <aspect>_<sentiment>; mốc so sánh (tất cả = 0) là 'không nhắc' (none)."""
    return pd.DataFrame({f"{a}_{s}": (df[a] == s).astype(float).to_numpy()
                         for a in ASPECTS for s in SENTIMENTS})


def star_regression(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> tuple[pd.DataFrame, float]:
    """Hồi quy tuyến tính n_star ~ 30 biến 0/1. Trả về (bảng hệ số, R²).

    coef: số sao thay đổi trung bình khi khía cạnh có cảm xúc đó (so với không nhắc),
          giữ nguyên các khía cạnh khác.
    ci_low/ci_high: khoảng tin cậy 95% bằng bootstrap (lấy mẫu lại các review).
    freq: tỷ lệ review có biến đó = 1. impact = coef × freq: mức kéo sao trên TOÀN tập
          (khía cạnh nặng nhưng hiếm có impact nhỏ).
    Biến không bao giờ xuất hiện trong dữ liệu bị bỏ.
    """
    df = _int_star(df)
    X = _design_matrix(df)
    X = X.loc[:, X.sum() > 0]
    y = df["n_star"].to_numpy(dtype=float)
    model = LinearRegression().fit(X, y)
    r2 = float(model.score(X, y))

    rng = np.random.default_rng(seed)
    Xv, n = X.to_numpy(), len(y)
    boots = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = LinearRegression().fit(Xv[idx], y[idx]).coef_

    names = X.columns.str.rsplit("_", n=1)
    table = pd.DataFrame({
        "feature": X.columns,
        "aspect": [p[0] for p in names],
        "sentiment": [p[1] for p in names],
        "coef": model.coef_,
        "ci_low": np.percentile(boots, 2.5, axis=0),
        "ci_high": np.percentile(boots, 97.5, axis=0),
        "freq": X.mean().to_numpy(),
    })
    table["impact"] = table["coef"] * table["freq"]
    return table.sort_values("coef").reset_index(drop=True), r2


# ---------------------------------------------------------------- điểm cao nhưng có phàn nàn

def _neg_aspects(df: pd.DataFrame) -> pd.Series:
    neg = df[ASPECTS] == "negative"
    return neg.apply(lambda r: [a for a in ASPECTS if r[a]], axis=1)


def high_star_complaints(df: pd.DataFrame, min_star: int = 4) -> pd.DataFrame:
    """Review có n_star >= min_star và ít nhất một khía cạnh negative, kèm cột neg_aspects (list)."""
    df = _int_star(df)
    has_neg = (df[ASPECTS] == "negative").any(axis=1)
    out = df[(df["n_star"] >= min_star) & has_neg].copy()
    out["neg_aspects"] = _neg_aspects(out) if len(out) else pd.Series(dtype=object)
    return out


def complaint_summary(df: pd.DataFrame, min_star: int = 4) -> dict:
    """Số review điểm cao, số có phàn nàn, tỷ lệ %, và số lần bị chê của từng khía cạnh trong nhóm đó.

    aspect_counts kèm pct_of_complaints = % review (trong nhóm có phàn nàn) chê khía cạnh đó.
    """
    df = _int_star(df)
    high = df[df["n_star"] >= min_star]
    comp = high_star_complaints(df, min_star)
    counts = pd.Series({a: int((comp[a] == "negative").sum()) for a in ASPECTS}, name="count")
    counts = counts.sort_values(ascending=False)
    aspect_counts = pd.DataFrame({
        "count": counts,
        "pct_of_complaints": 100 * counts / len(comp) if len(comp) else 0.0,
    })
    return {
        "n_high": len(high),
        "n_complaints": len(comp),
        "pct": 100 * len(comp) / len(high) if len(high) else 0.0,
        "n_neg_mean": float(comp["neg_aspects"].str.len().mean()) if len(comp) else 0.0,
        "aspect_counts": aspect_counts,
    }


def low_star_all_positive(df: pd.DataFrame, max_star: int = 2) -> pd.DataFrame:
    """Review <= max_star sao mà chỉ có positive (không negative/neutral): nghi nhiễu nhãn."""
    df = _int_star(df)
    labels = df[ASPECTS]
    only_pos = (labels == "positive").any(axis=1) & ~labels.isin(["negative", "neutral"]).any(axis=1)
    return df[(df["n_star"] <= max_star) & only_pos].copy()


# ---------------------------------------------------------------- chạy trên dự đoán (mức hệ thống)

def compare_gold_pred(gold: pd.DataFrame, pred: pd.DataFrame, min_star: int = 4) -> dict:
    """So 'điểm cao có phàn nàn' tính trên nhãn gold và trên nhãn dự đoán (cùng tập review).

    pred: id + 10 cột khía cạnh (vd. predictions/pred_tfidf_val.csv). n_star, text lấy từ gold.
    Trả về: summary (bảng so sánh số lượng, %, top khía cạnh), và precision/recall của cờ
    "review điểm cao có phàn nàn" khi coi gold là đúng.
    """
    gold = _int_star(gold).set_index("id")
    pred = pred.set_index("id").loc[gold.index]
    pred_full = gold[["text", "n_star"]].join(pred[ASPECTS]).reset_index()
    gold_full = gold.reset_index()

    sg, sp = complaint_summary(gold_full, min_star), complaint_summary(pred_full, min_star)
    flag_g = set(high_star_complaints(gold_full, min_star)["id"])
    flag_p = set(high_star_complaints(pred_full, min_star)["id"])
    tp = len(flag_g & flag_p)

    summary = pd.DataFrame({
        "gold": [sg["n_high"], sg["n_complaints"], round(sg["pct"], 1),
                 ", ".join(sg["aspect_counts"].index[:3])],
        "pred": [sp["n_high"], sp["n_complaints"], round(sp["pct"], 1),
                 ", ".join(sp["aspect_counts"].index[:3])],
    }, index=["review điểm cao", "có phàn nàn", "% có phàn nàn", "top 3 khía cạnh bị chê"])
    aspects = pd.DataFrame({"gold": sg["aspect_counts"]["count"],
                            "pred": sp["aspect_counts"]["count"]}).loc[ASPECTS]
    return {
        "summary": summary,
        "aspect_counts": aspects,
        "precision": tp / len(flag_p) if flag_p else 0.0,
        "recall": tp / len(flag_g) if flag_g else 0.0,
    }
