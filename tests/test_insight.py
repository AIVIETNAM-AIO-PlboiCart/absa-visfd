"""Test cho src/insight/analysis.py bằng DataFrame giả."""
import numpy as np
import pandas as pd
import pytest

from src.common.labels import ASPECTS, NONE
from src.insight.analysis import (aspect_report, complaint_summary, compare_gold_pred,
                                  high_star_complaints, low_star_all_positive,
                                  star_by_aspect_sentiment, star_regression)


def _df(rows):
    """rows: list (n_star, {aspect: sentiment}). Khía cạnh không ghi = none. n_star dạng chuỗi như read_gold."""
    out = []
    for i, (star, labels) in enumerate(rows):
        r = {"id": f"x_{i:05d}", "text": f"review {i}", "n_star": str(star), "has_others": "0"}
        r.update({a: labels.get(a, NONE) for a in ASPECTS})
        out.append(r)
    return pd.DataFrame(out)


DF = _df([
    (5, {"BATTERY": "negative", "GENERAL": "positive"}),   # điểm cao có phàn nàn
    (4, {"CAMERA": "negative", "BATTERY": "negative"}),    # điểm cao có phàn nàn (2 khía cạnh)
    (5, {"GENERAL": "positive"}),                          # điểm cao, không phàn nàn
    (3, {"BATTERY": "negative"}),                          # 3 sao: không tính là điểm cao
    (1, {"PRICE": "positive"}),                            # 1 sao toàn khen -> nghi nhiễu
    (2, {"PRICE": "positive", "SCREEN": "neutral"}),       # có neutral -> không tính
])


def test_high_star_complaints():
    out = high_star_complaints(DF, min_star=4)
    assert list(out["id"]) == ["x_00000", "x_00001"]
    assert out["neg_aspects"].tolist() == [["BATTERY"], ["CAMERA", "BATTERY"]]


def test_complaint_summary():
    s = complaint_summary(DF, min_star=4)
    assert (s["n_high"], s["n_complaints"]) == (3, 2)
    assert s["pct"] == pytest.approx(200 / 3)
    assert s["n_neg_mean"] == pytest.approx(1.5)
    assert s["aspect_counts"].loc["BATTERY", "count"] == 2
    assert s["aspect_counts"].loc["BATTERY", "pct_of_complaints"] == pytest.approx(100)
    assert s["aspect_counts"].index[0] == "BATTERY"


def test_low_star_all_positive():
    assert list(low_star_all_positive(DF)["id"]) == ["x_00004"]


def test_star_by_aspect_sentiment():
    t = star_by_aspect_sentiment(DF).set_index("aspect")
    assert t.loc["BATTERY", "negative"] == pytest.approx(4.0)       # (5 + 4 + 3) / 3
    assert t.loc["BATTERY", "n_negative"] == 3
    assert t.loc["BATTERY", NONE] == pytest.approx((5 + 1 + 2) / 3)
    assert t.loc["BATTERY", "delta_neg"] == pytest.approx(4.0 - 8 / 3)
    assert np.isnan(t.loc["STORAGE", "negative"])


def test_aspect_report_pct_sum_100():
    r = aspect_report(DF).set_index("aspect")
    assert r.loc["BATTERY", "mentions"] == 3
    mentioned = r[r["mentions"] > 0]
    total = mentioned[["positive_pct", "negative_pct", "neutral_pct"]].sum(axis=1)
    assert np.allclose(total, 100)


def test_star_regression_recovers_negative_effect():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(400):
        bat = rng.choice(["negative", "positive", NONE])
        star = {"negative": 2, "positive": 5, NONE: 4}[bat]
        rows.append((star, {"BATTERY": bat}))
    table, r2 = star_regression(_df(rows), n_boot=50)
    t = table.set_index("feature")
    assert t.loc["BATTERY_negative", "coef"] == pytest.approx(-2, abs=1e-6)
    assert t.loc["BATTERY_positive", "coef"] == pytest.approx(1, abs=1e-6)
    assert t.loc["BATTERY_negative", "ci_high"] < 0
    assert r2 == pytest.approx(1)
    assert "STORAGE_negative" not in t.index     # biến không xuất hiện bị bỏ


def test_compare_gold_pred_identical():
    pred = DF[["id"] + ASPECTS]
    c = compare_gold_pred(DF, pred)
    assert c["precision"] == 1 and c["recall"] == 1
    assert (c["aspect_counts"]["gold"] == c["aspect_counts"]["pred"]).all()
