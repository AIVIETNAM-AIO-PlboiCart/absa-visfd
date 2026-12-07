"""TF-IDF + Logistic Regression/SVM: mỗi khía cạnh một classifier 4 lớp.

Một vectorizer TF-IDF fit một lần trên train, dùng chung cho cả 10 classifier.
Lớp của mỗi classifier: positive/negative/neutral/none.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.common.labels import ASPECTS

from .text import NORMALIZERS


class _Constant:
    """Classifier giả cho khía cạnh chỉ có 1 lớp trong train."""

    def __init__(self, label: str):
        self.label = label

    def predict(self, X):
        return [self.label] * X.shape[0]


def _make_vectorizers(cfg: dict) -> list[TfidfVectorizer]:
    """cfg["features"] là list các khối {analyzer, ngram_range, min_df, max_features, ...}."""
    vecs = []
    for f in cfg["features"]:
        f = dict(f)
        f["ngram_range"] = tuple(f.get("ngram_range", (1, 1)))
        f.setdefault("sublinear_tf", True)
        vecs.append(TfidfVectorizer(**f))
    return vecs


def _make_clf(cfg: dict):
    name = cfg.get("clf", "lr")
    C = cfg.get("C", 1.0)
    cw = cfg.get("class_weight")
    if name == "lr":
        return LogisticRegression(C=C, class_weight=cw, max_iter=2000)
    if name == "svm":
        return LinearSVC(C=C, class_weight=cw)
    raise ValueError(f"clf không hợp lệ: {name} (chọn 'lr' hoặc 'svm')")


class TfidfABSA:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.normalize = NORMALIZERS[cfg.get("normalize", "none")]
        self.vectorizers = _make_vectorizers(cfg)
        self.classifiers: dict = {}

    def _prep(self, texts) -> list[str]:
        return [self.normalize(t) for t in texts]

    def _transform(self, texts):
        texts = self._prep(texts)
        return hstack([v.transform(texts) for v in self.vectorizers]).tocsr()

    def fit(self, texts, labels: pd.DataFrame) -> "TfidfABSA":
        prepped = self._prep(texts)
        for v in self.vectorizers:
            v.fit(prepped)
        X = hstack([v.transform(prepped) for v in self.vectorizers]).tocsr()
        for a in ASPECTS:
            y = labels[a].to_numpy()
            classes = set(y)
            if len(classes) == 1:
                self.classifiers[a] = _Constant(next(iter(classes)))
            else:
                self.classifiers[a] = _make_clf(self.cfg).fit(X, y)
        return self

    def predict(self, texts) -> pd.DataFrame:
        """texts: list/Series các bình luận, hoặc MỘT chuỗi. Trả về DataFrame 10 cột khía cạnh."""
        if isinstance(texts, str):  # một câu: không duyệt từng ký tự
            texts = [texts]
        X = self._transform(texts)
        return pd.DataFrame({a: list(self.classifiers[a].predict(X)) for a in ASPECTS})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TfidfABSA":
        return joblib.load(path)
