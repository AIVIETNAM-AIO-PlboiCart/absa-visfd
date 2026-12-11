"""Train TF-IDF + LR/SVM, dự đoán một split và ghi file pred.

Cách gọi (từ gốc repo):
    python -m src.tfidf.train --config default --split test

Output:
    predictions/pred_tfidf[_<config>]_<split>.csv   (cấu hình default thì không có _<config>)
    models/tfidf/<config>.joblib                     (không commit)

File chính thức (cấu hình đã chốt, đặt tên method bằng --name tfidf):
    python -m src.tfidf.train --config combo_prep --split test --name tfidf
    → predictions/pred_tfidf_test.csv, models/tfidf/model_tfidf.joblib (model cho API/demo)

Không dùng split test để tuning. Khi chạy ``--split test`` sau khi chốt cấu hình,
model được fit lại trên ``train + val`` rồi mới sinh file test.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from src.common.config import get_path
from src.common.console import setup_console
from src.common.io import read_gold, write_pred

from .model import TfidfABSA

CONFIG_FILE = Path(__file__).with_name("configs.yaml")


def load_config(name: str) -> dict:
    configs = load_all_configs()
    if name not in configs:
        raise KeyError(f"Không có cấu hình '{name}' trong {CONFIG_FILE}. Có: {list(configs)}")
    return configs[name]


def pred_filename(config: str, split: str, method_name: str | None = None) -> str:
    name = method_name or ("tfidf" if config == "default" else f"tfidf_{config}")
    return f"pred_{name}_{split}.csv"


def model_filename(config: str, method_name: str | None = None) -> str:
    """Có --name (file chính thức): model_<name>.joblib. Không có: <config>.joblib (chạy thử)."""
    return f"model_{method_name}.joblib" if method_name else f"{config}.joblib"


def load_all_configs() -> dict:
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(split: str) -> pd.DataFrame:
    return read_gold(get_path("processed_dir") / f"gold_{split}.csv")


def fit_predict(cfg: dict, train: pd.DataFrame, target: pd.DataFrame):
    """Train trên train, dự đoán target. Trả về (model, pred có cột id, train_s, ms/bình luận)."""
    t0 = time.perf_counter()
    model = TfidfABSA(cfg).fit(train["text"], train)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = model.predict(target["text"])
    infer_s = time.perf_counter() - t0
    pred.insert(0, "id", target["id"].to_numpy())
    return model, pred, train_s, 1000 * infer_s / len(target)


def run(config: str, split: str, method_name: str | None = None,
        save_model: bool = True) -> dict:
    cfg = load_config(config)
    target = load_split(split)
    # Development predictions fit only on train.  The explicit final test run
    # fits on train+val after the configuration has already been selected.
    fit_df = load_split("train")
    if split == "test":
        fit_df = pd.concat([fit_df, load_split("val")], ignore_index=True)
    model, pred, train_s, ms = fit_predict(cfg, fit_df, target)

    out = get_path("predictions_dir") / pred_filename(config, split, method_name)
    write_pred(pred, out)
    model_file = None
    if save_model:
        model.config_name = config  # ghi lại cấu hình gốc vào model, để biết model_tfidf là combo_prep
        model_file = get_path("models_dir") / "tfidf" / model_filename(config, method_name)
        model.save(model_file)

    return {"config": config, "split": split, "pred_file": out, "model_file": model_file,
            "train_s": train_s,
            "ms_per_review": ms, "n": len(target)}


def main(argv=None) -> None:
    setup_console()
    p = argparse.ArgumentParser(description="Train TF-IDF + LR/SVM, ghi file dự đoán")
    p.add_argument("--config", default="default", help="tên cấu hình trong src/tfidf/configs.yaml")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--name", default=None, help="ghi đè tên method trong tên file pred")
    p.add_argument("--no-save-model", action="store_true")
    args = p.parse_args(argv)

    info = run(args.config, args.split, args.name, save_model=not args.no_save_model)
    print(f"Cấu hình: {info['config']} | split: {info['split']} | {info['n']} bình luận")
    print(f"Thời gian train: {info['train_s']:.1f}s | suy luận: {info['ms_per_review']:.3f} ms/bình luận")
    print(f"Đã ghi: {info['pred_file']}")
    if info["model_file"]:
        print(f"Model : {info['model_file']}")
    if args.split == "test":
        print("Lưu ý: KHÔNG tự chấm test. Leader chấm một lần cuối dự án.")


if __name__ == "__main__":
    main()
