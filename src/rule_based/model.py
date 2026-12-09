"""Baseline rule-based cho ABSA: từ khóa khía cạnh + sentiment lexicon + phủ định đơn giản.

Từ vựng và tham số nằm trong lexicon.yaml; file này chỉ chứa luật.

Với mỗi bình luận:
    preprocess_text -> tách mệnh đề -> khớp cụm dài nhất -> gán từ cảm xúc cho khía cạnh gần nhất
    -> xét phủ định -> gộp điểm theo khía cạnh.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from src.common.labels import ASPECTS, NONE
from src.preprocessing import preprocess_text

LEXICON_FILE = Path(__file__).with_name("lexicon.yaml")
POLARITY = {"positive": 1, "negative": -1, "neutral": 0}

# Từ (chữ/số), hoặc một ký tự không phải khoảng trắng (dấu câu, emoji).
_TOKEN = re.compile(r"[^\W_]+|\S")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text)


@dataclass
class Match:
    start: int
    end: int
    value: object


class PhraseMatcher:
    """Khớp nguyên từ, từ trái sang phải, ưu tiên cụm dài nhất, không chồng lấn."""

    def __init__(self, phrases: dict[tuple[str, ...], object]):
        self.phrases = phrases
        self.max_len = max((len(k) for k in phrases), default=0)

    def find(self, tokens: list[str]) -> list[Match]:
        matches, i = [], 0
        while i < len(tokens):
            for n in range(min(self.max_len, len(tokens) - i), 0, -1):
                key = tuple(tokens[i:i + n])
                if key in self.phrases:
                    matches.append(Match(i, i + n, self.phrases[key]))
                    i += n
                    break
            else:
                i += 1
        return matches


def _key(phrase: str) -> tuple[str, ...]:
    # Khóa lexicon đi qua cùng bước tiền xử lý với bình luận để khớp cùng dạng.
    return tuple(tokenize(preprocess_text(str(phrase))))


class RuleBasedABSA:
    def __init__(self, lexicon: dict | None = None):
        if lexicon is None:
            with open(LEXICON_FILE, encoding="utf-8") as f:
                lexicon = yaml.safe_load(f)

        self.params = lexicon["params"]
        self.defaults = lexicon["default_sentiment"]
        self.no_generic = set(self.params.get("no_generic_sentiment", []))

        # Từ khóa khía cạnh: cụm -> khía cạnh.
        aspects: dict = {}
        for aspect, phrases in lexicon["aspects"].items():
            for phrase in phrases:
                aspects[_key(phrase)] = aspect
        for phrase in lexicon["ignore"]:            # giữ chỗ để cụm ngắn bên trong không khớp
            aspects[_key(phrase)] = None
        self.aspect_matcher = PhraseMatcher(aspects)

        # Từ cảm xúc: cụm -> {khía cạnh hoặc None (từ chung): điểm}.
        opinions: dict = {}
        for polarity, phrases in lexicon["sentiment"].items():
            for phrase in phrases:
                opinions.setdefault(_key(phrase), {})[None] = POLARITY[polarity]
        for aspect, groups in lexicon["aspect_sentiment"].items():
            for polarity, phrases in groups.items():
                for phrase in phrases:
                    opinions.setdefault(_key(phrase), {})[aspect] = POLARITY[polarity]
        # "implicit": luôn tính cho khía cạnh ghi trong lexicon.
        # "fallback": chỉ tính cho khía cạnh đó khi mệnh đề không nêu khía cạnh nào.
        for kind in ("implicit", "fallback"):
            for aspect, groups in lexicon[kind].items():
                for polarity, phrases in groups.items():
                    for phrase in phrases:
                        opinions.setdefault(_key(phrase), {})[kind] = (aspect, POLARITY[polarity])
        self.opinion_matcher = PhraseMatcher(opinions)

        self.negators = PhraseMatcher({_key(p): True for p in lexicon["negators"]})
        self.not_negation = PhraseMatcher({_key(p): True for p in lexicon["not_negation"]})
        breakers = [re.escape(preprocess_text(p)) for p in lexicon["clause_breakers"]]
        self.splitter = re.compile(
            r"[.!?;,\n()]+|(?<!\w)(?:" + "|".join(breakers) + r")(?!\w)"
        )

    def split_clauses(self, text: str) -> list[list[str]]:
        return [t for t in (tokenize(c) for c in self.splitter.split(text)) if t]

    def _is_negated(self, tokens: list[str], start: int) -> bool:
        """Có từ phủ định trong `negation_window` từ ngay trước vị trí start không."""
        window = tokens[max(0, start - self.params["negation_window"]):start]
        blocked = {i for m in self.not_negation.find(window) for i in range(m.start, m.end)}
        return any(m.start not in blocked for m in self.negators.find(window))

    def _apply_negation(self, score: int) -> int:
        if score > 0:
            return -1                               # "không tốt" -> chê
        return self.params["negated_negative"]      # "không lag" -> khen (chỉnh được)

    def predict_one(self, text: str) -> dict[str, str]:
        scores: dict[str, list[int]] = {}   # khía cạnh -> điểm của từng từ cảm xúc
        mentioned: set[str] = set()

        for tokens in self.split_clauses(preprocess_text(text)):
            found = self.aspect_matcher.find(tokens)
            targets = [t for t in found if t.value]
            ignored = [t for t in found if not t.value]
            mentioned.update(t.value for t in targets)

            for op in self.opinion_matcher.find(tokens):
                # "đánh giá tốt": cụm "giá tốt" bắt đầu giữa cụm bị bỏ qua nên không tính.
                if any(t.start < op.start < t.end for t in ignored):
                    continue
                entry = op.value
                negated = self._is_negated(tokens, op.start)

                if "implicit" in entry:
                    aspect, score = entry["implicit"]
                else:
                    aspect, score = self._assign(entry, op, targets)
                    if aspect is None:
                        continue
                if negated and score != 0:
                    score = self._apply_negation(score)
                mentioned.add(aspect)
                scores.setdefault(aspect, []).append(score)

        result = dict.fromkeys(ASPECTS, NONE)
        for aspect in mentioned:
            result[aspect] = self._combine(aspect, scores.get(aspect))
        return result

    def _assign(self, entry: dict, op: Match, targets: list[Match]):
        """Chọn khía cạnh cho một từ cảm xúc trong mệnh đề. Trả về (khía cạnh, điểm)."""
        # Khoảng cách tính bằng số từ giữa hai cụm; bằng nhau thì lấy khía cạnh đứng trước.
        ordered = sorted(
            targets, key=lambda t: (max(t.start - op.end, op.start - t.end, 0), t.start > op.start)
        )
        if "fallback" in entry:
            aspect, score = entry["fallback"]
            if not targets:
                return aspect, score
            return ordered[0].value, entry.get(ordered[0].value, score)
        for target in ordered:
            if target.value in entry:               # nghĩa riêng theo khía cạnh được ưu tiên
                return target.value, entry[target.value]
            if None in entry and target.value not in self.no_generic:
                return target.value, entry[None]
        # Khen/chê không gắn được với khía cạnh nào -> đánh giá chung.
        if None in entry and all(t.value in self.no_generic for t in targets):
            return "GENERAL", entry[None]
        return None, 0

    def _combine(self, aspect: str, scores: list[int] | None) -> str:
        if not scores:
            return self.defaults[aspect]            # có nhắc nhưng không thấy từ cảm xúc
        total = sum(scores)
        if total > 0:
            return "positive"
        if total < 0:
            return "negative"
        return "neutral"

    def predict(self, texts: Iterable[str]) -> pd.DataFrame:
        return pd.DataFrame([self.predict_one(t) for t in texts], columns=ASPECTS)
