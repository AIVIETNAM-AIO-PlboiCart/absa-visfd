"""Chạy nhiều cấu hình TF-IDF trên val, chấm bằng evaluate.compute_metrics, ghi một bảng so sánh.

Cách gọi (từ gốc repo):
    python -m src.tfidf.run_experiments                       # mọi cấu hình trong configs.yaml
    python -m src.tfidf.run_experiments --configs default svm # chỉ vài cấu hình
    python -m src.tfidf.run_experiments --save-pred           # ghi thêm predictions/pred_tfidf_<cfg>_val.csv

Output:
    results/tfidf_experiments.csv            (không commit): mỗi dòng một cấu hình, metric tổng + Joint F1 từng khía cạnh
    bảng markdown in ra màn hình             -> dán vào src/tfidf/EXPERIMENTS.md

CHỈ chạy trên val. Không có tùy chọn test: test sinh một lần bằng train.py với cấu hình tốt nhất.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from evaluate import align, compute_metrics
from src.common.config import get_path
from src.common.console import setup_console
from src.common.io import write_pred

from .train import fit_predict, load_all_configs, load_split, pred_filename

SPLIT = "val"
MAIN_COLS = ["config", "joint_micro_f1", "joint_macro_f1", "aspect_micro_f1",
             "aspect_macro_f1", "sentiment_acc", "sentiment_macro_f1", "n_features",
             "train_s", "ms_per_review"]


def evaluate_config(name: str, cfg: dict, train: pd.DataFrame, gold: pd.DataFrame,
                    save_pred: bool = False) -> dict:
    """Train một cấu hình, chấm trên gold (val). Trả về một dòng kết quả."""
    model, pred, train_s, ms = fit_predict(cfg, train, gold)
    if save_pred:
        write_pred(pred, get_path("predictions_dir") / pred_filename(name, SPLIT))

    g, p = align(gold, pred)
    res = compute_metrics(g, p)
    row = {"config": name, **res["overall"],
           "n_features": sum(len(v.vocabulary_) for v in model.vectorizers),
           "train_s": train_s, "ms_per_review": ms}
    for _, r in res["per_aspect"].iterrows():
        row[f"joint_f1_{r['aspect']}"] = r["joint_f1"]
    return row


def to_markdown(df: pd.DataFrame) -> str:
    """Bảng markdown, sắp theo Joint F1 micro giảm dần (không cần thư viện tabulate)."""
    df = df[MAIN_COLS].sort_values("joint_micro_f1", ascending=False)
    lines = ["| " + " | ".join(MAIN_COLS) + " |", "|" + "---|" * len(MAIN_COLS)]
    for _, r in df.iterrows():
        cells = []
        for c in MAIN_COLS:
            v = r[c]
            if c == "n_features":
                cells.append(f"{int(v)}")
            elif c in ("train_s", "ms_per_review"):
                cells.append(f"{v:.3f}" if c == "ms_per_review" else f"{v:.1f}")
            elif isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    setup_console()
    p = argparse.ArgumentParser(description="So sánh các cấu hình TF-IDF trên val")
    p.add_argument("--configs", nargs="*", default=None, help="tên cấu hình (mặc định: tất cả)")
    p.add_argument("--save-pred", action="store_true", help="ghi file pred cho từng cấu hình")
    p.add_argument("--out", default=None, help="file CSV kết quả (mặc định results/tfidf_experiments.csv)")
    args = p.parse_args(argv)

    configs = load_all_configs()
    names = args.configs or list(configs)
    unknown = [n for n in names if n not in configs]
    if unknown:
        raise KeyError(f"Không có cấu hình {unknown}. Có: {list(configs)}")

    train, gold = load_split("train"), load_split(SPLIT)
    rows = []
    for name in names:
        try:
            row = evaluate_config(name, configs[name], train, gold, args.save_pred)
        except ImportError as e:  # vd. prep_a khi module của A chưa merge
            print(f"[bỏ qua] {name}: {e}")
            continue
        rows.append(row)
        print(f"{name:<14} Joint F1 micro {row['joint_micro_f1']:.4f} | "
              f"train {row['train_s']:.1f}s | {row['ms_per_review']:.3f} ms/bình luận")

    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else get_path("results_dir") / "tfidf_experiments.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"\nĐã ghi {out}\n")
    print(to_markdown(df))


if __name__ == "__main__":
    main()
