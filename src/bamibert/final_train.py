"""Train the final BamiBERT artifact on train+val and evaluate it on test.

The normal ``src.bamibert.train`` command is the development stage:
train on ``train``, select the epoch with ``val``, and save ``best_model.pt``.
This module is the explicit final stage.  It starts a fresh model, fits it on
the concatenation of ``train`` and ``val`` for the selected number of epochs,
then evaluates the resulting artifact once on ``test``.

Example::

    python -m src.bamibert.final_train \
        --model m6 \
        --dev_checkpoint models/bamibert_m6/best_model.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig

from src.bamibert.artifacts import load_tokenizer
from src.bamibert.dataset import (
    DEFAULT_BACKBONE,
    ABSADataset,
    load_split_dataframe,
    make_collate_fn,
)
from src.bamibert.models import build_model
from src.bamibert.train import (
    build_cosine_scheduler,
    build_optimizer,
    evaluate_model,
    get_amp_settings,
    save_checkpoint_atomic,
    set_seed,
    train_one_epoch,
)
from src.common.config import get_path
from src.common.console import setup_console
from src.common.io import write_pred
from src.common.labels import ASPECTS


DEFAULT_SCHEDULE = {
    "batch_size": 16,
    "grad_accum_steps": 1,
    "warmup_ratio": 0.1,
    "lr": 2e-5,
    "head_lr": 1e-4,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
}


def _load_state(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint không phải dict PyTorch: {path}")
    return state


def _load_schedule(dev_checkpoint: Path, schedule_checkpoint: Path | None) -> dict:
    """Reuse the development optimizer schedule when it is available."""
    source = schedule_checkpoint or dev_checkpoint.with_name("last_checkpoint.pt")
    if not source.is_file():
        return dict(DEFAULT_SCHEDULE)
    state = _load_state(source)
    schedule = state.get("train_schedule")
    if not isinstance(schedule, dict):
        return dict(DEFAULT_SCHEDULE)
    merged = dict(DEFAULT_SCHEDULE)
    for key in DEFAULT_SCHEDULE:
        if key in schedule:
            merged[key] = schedule[key]
    return merged


def _resolve_artifact_sources(dev_checkpoint: Path, cfg: dict):
    backbone_name = cfg.get("backbone_name", DEFAULT_BACKBONE)
    backbone_revision = cfg.get("backbone_revision")
    tokenizer_dir = dev_checkpoint.parent / "tokenizer"
    tokenizer = (
        load_tokenizer(tokenizer_dir)
        if tokenizer_dir.is_dir()
        else load_tokenizer(backbone_name, revision=backbone_revision)
    )

    encoder_config = None
    if cfg.get("model_type") != "bilstm":
        encoder_dir = dev_checkpoint.parent / "encoder_config"
        if encoder_dir.is_dir():
            encoder_config = AutoConfig.from_pretrained(encoder_dir)
        else:
            kwargs = {"revision": backbone_revision} if backbone_revision else {}
            encoder_config = AutoConfig.from_pretrained(backbone_name, **kwargs)
    return tokenizer, encoder_config


def _make_loader(
    df: pd.DataFrame,
    text_col: str,
    tokenizer,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    max_length: int,
    shuffle: bool,
) -> DataLoader:
    extra = (
        {"persistent_workers": True, "prefetch_factor": 2}
        if num_workers > 0
        else {}
    )
    return DataLoader(
        ABSADataset(df, text_col=text_col, has_labels=True),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer, max_length=max_length),
        **extra,
    )


def run_final_training(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    dev_checkpoint = Path(args.dev_checkpoint)
    dev_state = _load_state(dev_checkpoint)
    model_type = str(dev_state.get("model_type", ""))
    if model_type not in {"bilstm", "m1", "m3", "m6"}:
        raise ValueError(f"Checkpoint có model_type không hợp lệ: {model_type!r}")
    if args.model and args.model != model_type:
        raise ValueError(
            f"--model={args.model} không khớp checkpoint model_type={model_type}"
        )

    cfg = dict(dev_state.get("model_config", {}))
    use_raw_text = bool(cfg.get("use_raw_text", False))
    tokenizer, encoder_config = _resolve_artifact_sources(dev_checkpoint, {**cfg, "model_type": model_type})

    train_df, train_text_col = load_split_dataframe("train", use_raw_text=use_raw_text)
    val_df, val_text_col = load_split_dataframe("val", use_raw_text=use_raw_text)
    test_df, test_text_col = load_split_dataframe("test", use_raw_text=use_raw_text)
    if train_text_col != val_text_col or train_text_col != test_text_col:
        raise ValueError("train/val/test đang dùng các cột text khác nhau")
    fit_df = pd.concat([train_df, val_df], ignore_index=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = get_amp_settings(args.amp, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    schedule = _load_schedule(dev_checkpoint, Path(args.schedule_checkpoint) if args.schedule_checkpoint else None)
    for name in ("batch_size", "grad_accum_steps", "warmup_ratio", "lr", "head_lr", "weight_decay", "max_grad_norm"):
        override = getattr(args, name, None)
        if override is not None:
            schedule[name] = override

    epochs = args.epochs or int(dev_state.get("epoch") or 1)
    if epochs < 1:
        raise ValueError("Số epoch final phải >= 1")
    run_name = "bilstm" if model_type == "bilstm" else f"bamibert_{model_type}"
    output_dir = Path(args.output_dir) if args.output_dir else get_path("models_dir") / f"{run_name}_final"
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_out = Path(args.pred_out) if args.pred_out else get_path("predictions_dir") / f"pred_{run_name}_test.csv"

    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(output_dir / "tokenizer")
    if encoder_config is not None and hasattr(encoder_config, "save_pretrained"):
        encoder_config.save_pretrained(output_dir / "encoder_config")

    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else int(cfg.get("vocab_size", 20481))
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    pad_token_id = 1 if pad_token_id is None else int(pad_token_id)
    model_config = {
        **cfg,
        "backbone_name": cfg.get("backbone_name", DEFAULT_BACKBONE),
        "num_aspects": int(cfg.get("num_aspects", len(ASPECTS))),
        "d_model": int(cfg.get("d_model", 256)),
        "num_heads": int(cfg.get("num_heads", 4)),
        "embed_dim": int(cfg.get("embed_dim", 256)),
        "num_layers": int(cfg.get("num_layers", 2)),
        "vocab_size": vocab_size,
        "pad_token_id": pad_token_id,
        "dropout": float(cfg.get("dropout", 0.1)),
        "max_length": int(cfg.get("max_length", 256)),
        "use_raw_text": use_raw_text,
    }
    model = build_model(
        model_type=model_type,
        backbone_name=model_config["backbone_name"],
        backbone_revision=model_config.get("backbone_revision"),
        num_aspects=model_config["num_aspects"],
        d_model=model_config["d_model"],
        num_heads=model_config["num_heads"],
        embed_dim=model_config["embed_dim"],
        num_layers=model_config["num_layers"],
        vocab_size=model_config["vocab_size"],
        pad_token_id=model_config["pad_token_id"],
        dropout=model_config["dropout"],
        encoder_config=encoder_config,
    ).to(device)

    fit_loader = _make_loader(
        fit_df,
        train_text_col,
        tokenizer,
        int(schedule["batch_size"]),
        args.num_workers,
        device,
        int(cfg.get("max_length", 256)),
        True,
    )
    test_loader = _make_loader(
        test_df,
        test_text_col,
        tokenizer,
        args.eval_batch_size,
        args.num_workers,
        device,
        int(cfg.get("max_length", 256)),
        False,
    )
    optimizer = build_optimizer(
        model,
        lr=float(schedule["lr"]),
        head_lr=float(schedule["head_lr"]),
        weight_decay=float(schedule["weight_decay"]),
    )
    steps_per_epoch = max(1, math.ceil(len(fit_loader) / int(schedule["grad_accum_steps"])))
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=int(total_steps * float(schedule["warmup_ratio"])),
        total_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = []
    last_path = output_dir / "last_final_checkpoint.pt"
    final_path = output_dir / "final_model.pt"
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=fit_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_accum_steps=int(schedule["grad_accum_steps"]),
            max_grad_norm=float(schedule["max_grad_norm"]),
            epoch=epoch,
            total_epochs=epochs,
            show_progress=not args.quiet,
        )
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6)})
        save_checkpoint_atomic(
            {
                "model_type": model_type,
                "model_config": model_config,
                "train_schedule": schedule,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "selection_epoch": int(dev_state.get("epoch") or epochs),
                "selection_split": "val",
                "train_splits": ["train", "val"],
                "history": history,
            },
            last_path,
        )
        print(f"Final epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f}")

    save_checkpoint_atomic(
        {
            "model_type": model_type,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "epoch": epochs,
            "selection_epoch": int(dev_state.get("epoch") or epochs),
            "selection_split": "val",
            "best_score": dev_state.get("best_score"),
            "train_splits": ["train", "val"],
            "history": history,
        },
        final_path,
    )

    _, test_metrics, pred_df = evaluate_model(
        model=model,
        loader=test_loader,
        gold_df=test_df,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        show_progress=False,
    )
    write_pred(pred_df, pred_out)
    metrics_path = output_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu final checkpoint: {final_path}")
    print(f"Đã lưu prediction test: {pred_out}")
    print(f"Test Joint micro-F1: {test_metrics['joint_micro_f1']:.4f}")
    return {
        "final_model_path": str(final_path),
        "test_pred_path": str(pred_out),
        "test_metrics_path": str(metrics_path),
        "test_metrics": test_metrics,
        "selection_epoch": int(dev_state.get("epoch") or epochs),
        "final_epochs": epochs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train final BamiBERT on train+val and evaluate once on test"
    )
    p.add_argument("--dev_checkpoint", required=True, help="best_model.pt selected on val")
    p.add_argument("--model", choices=["bilstm", "m1", "m3", "m6"], default=None)
    p.add_argument("--schedule_checkpoint", default=None, help="Optional last_checkpoint.pt from development training")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--pred_out", default=None)
    p.add_argument("--epochs", type=int, default=None, help="Defaults to the selected epoch stored in best_model.pt")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--head_lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--warmup_ratio", type=float, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--max_grad_norm", type=float, default=None)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        p.error("--epochs phải >= 1")
    if args.batch_size is not None and args.batch_size < 1:
        p.error("--batch_size phải >= 1")
    if args.eval_batch_size < 1:
        p.error("--eval_batch_size phải >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    setup_console()
    run_final_training(parse_args(argv))


if __name__ == "__main__":
    main()
