"""Gợi ý từ cho lexicon: đếm n-gram đặc trưng theo nhãn, CHỈ trên train.

Cách gọi (từ gốc repo):
    python -m src.rule_based.analyze --aspect BATTERY
    python -m src.rule_based.analyze --aspect BATTERY --sentiment negative

Không có --sentiment: đếm n-gram hay gặp trong bình luận có nhắc khía cạnh (tất cả cảm xúc ngoại trừ "none").
Có --sentiment: đếm n-gram hay gặp khi khía cạnh mang cảm xúc mục tiêu đặt qua --sentiment (so với hai cảm xúc còn lại).
Chỉ in ra màn hình, không ghi file.
"""
from __future__ import annotations

import argparse
from collections import Counter

from src.common.config import get_path
from src.common.console import setup_console
from src.common.io import read_gold
from src.common.labels import ASPECTS, NONE, SENTIMENTS
from src.preprocessing import preprocess_text

from .model import tokenize


def ngrams(tokens: list[str], max_n: int = 3) -> set[str]:
    result = set()
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            result.add(" ".join(tokens[i:i + n]))
    return result


def main(argv=None) -> None:
    setup_console()
    p = argparse.ArgumentParser(description="n-gram đặc trưng theo nhãn trên train")
    p.add_argument("--aspect", required=True, choices=ASPECTS)
    p.add_argument("--sentiment", choices=SENTIMENTS)
    p.add_argument("--top", type=int, default=60)
    p.add_argument("--min-count", type=int, default=10)
    args = p.parse_args(argv)

    train = read_gold(get_path("processed_dir") / "gold_train.csv")
    labels = train[args.aspect]
    if args.sentiment:
        train, labels = train[labels != NONE], labels[labels != NONE]
        target = labels == args.sentiment
    else:
        target = labels != NONE

    inside, total = Counter(), Counter()
    for text, hit in zip(train["text"], target):
        grams = ngrams(tokenize(preprocess_text(text)))
        total.update(grams)
        if hit:
            inside.update(grams)

    # Xếp theo số lần trong nhóm đích x độ tinh khiết bình phương: ưu tiên từ vừa nhiều vừa đặc trưng.
    ranked = sorted(
        (g for g in inside if inside[g] >= args.min_count),
        key=lambda g: inside[g] * (inside[g] / total[g]) ** 2,
        reverse=True,
    )
    print(f"Tỷ lệ nền: {target.mean():.2f}")
    print(" | ".join(f"{g} {inside[g]}/{total[g]}" for g in ranked[:args.top]))


if __name__ == "__main__":
    main()
