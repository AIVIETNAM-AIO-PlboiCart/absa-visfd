"""Dự đoán một split bằng baseline rule-based và ghi file pred.

Cách gọi (từ gốc repo):
    python -m src.rule_based.predict --split test

Output: predictions/pred_rule_<split>.csv

KHÔNG dùng split test để chỉnh luật: file test chỉ sinh một lần vào cuối dự án.
"""
from __future__ import annotations

import argparse
import time

from src.common.config import get_path
from src.common.console import setup_console
from src.common.io import read_gold, write_pred

from .model import RuleBasedABSA


def main(argv=None) -> None:
    setup_console()
    p = argparse.ArgumentParser(description="Baseline rule-based, ghi file dự đoán")
    p.add_argument("--split", default="test", choices=["val", "test"], help="Split cần dự đoán; mặc định là test")
    args = p.parse_args(argv)

    data = read_gold(get_path("processed_dir") / f"gold_{args.split}.csv")
    model = RuleBasedABSA()
    start = time.perf_counter()
    pred = model.predict(data["text"])          # chỉ dùng văn bản, không dùng n_star hay nhãn
    elapsed = time.perf_counter() - start
    pred.insert(0, "id", data["id"].to_numpy())

    out = get_path("predictions_dir") / f"pred_rule_{args.split}.csv"
    write_pred(pred, out)
    print(f"{len(data)} bình luận | {1000 * elapsed / len(data):.3f} ms/bình luận")
    print(f"Đã ghi: {out}")
    if args.split == "test":
        print("Lưu ý: KHÔNG tự chấm test. Leader chấm một lần cuối dự án.")


if __name__ == "__main__":
    main()
