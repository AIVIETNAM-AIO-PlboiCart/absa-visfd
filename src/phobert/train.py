"""Script huấn luyện 4 model ABSA (BiLSTM, M1, M3, M6) với resume và early stopping.

Ví dụ chạy:
    python -m src.phobert.train --model bilstm --epochs 30 --head_lr 1e-3 --dropout 0.3 --patience 5
    python -m src.phobert.train --model m1 --epochs 30 --patience 5
    python -m src.phobert.train --model m3 --epochs 30 --patience 5 --resume auto
    python -m src.phobert.train --model m6 --epochs 30 --batch_size 32 --patience 5
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path

# Tránh cảnh báo deadlock khi dùng DataLoader nhiều worker trên Linux
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from evaluate import align, compute_metrics
from src.common.config import get_path, get_setting
from src.common.console import setup_console
from src.common.io import write_pred
from src.common.labels import ASPECTS
from src.phobert.dataset import (
    DEFAULT_BACKBONE,
    ABSADataset,
    load_split_dataframe,
    make_collate_fn,
    preds_to_dataframe,
)
from src.phobert.models import build_model


def default_run_name(model_type: str) -> str:
    """Tên mặc định cho thư mục model và file dự đoán theo model_type."""
    return "bilstm" if model_type == "bilstm" else f"bamibert_{model_type}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_settings(amp_mode: str, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Trả về (use_amp, amp_dtype, use_scaler)."""
    if device.type != "cuda" or amp_mode == "none":
        return False, torch.float32, False
    if amp_mode == "bf16":
        return True, torch.bfloat16, False
    if amp_mode == "fp16":
        return True, torch.float16, True
    if amp_mode == "auto":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    raise ValueError(f"Chế độ amp không hợp lệ: {amp_mode!r}")


def build_optimizer(
    model: nn.Module,
    lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Tạo AdamW tách learning rate cho encoder và heads, bỏ weight decay cho bias/LayerNorm."""
    no_decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            for param in module.parameters(recurse=False):
                no_decay_ids.add(id(param))

    groups: dict[tuple[str, str], list[nn.Parameter]] = {
        ("encoder", "decay"): [],
        ("encoder", "no_decay"): [],
        ("head", "decay"): [],
        ("head", "no_decay"): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        part = "encoder" if name.startswith("encoder.") else "head"
        # Bắt tất cả bias (gồm ".bias", "in_proj_bias", "lstm.bias_ih_l0_reverse")
        is_no_decay = ("bias" in name) or (id(param) in no_decay_ids)
        decay_key = "no_decay" if is_no_decay else "decay"
        groups[(part, decay_key)].append(param)

    param_groups = []
    specs = [
        (("encoder", "decay"), lr, weight_decay),
        (("encoder", "no_decay"), lr, 0.0),
        (("head", "decay"), head_lr, weight_decay),
        (("head", "no_decay"), head_lr, 0.0),
    ]
    for key, group_lr, group_wd in specs:
        if groups[key]:
            param_groups.append(
                {"params": groups[key], "lr": group_lr, "weight_decay": group_wd}
            )

    return torch.optim.AdamW(param_groups)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine decay có warmup và clamp progress <= 1.0 (tránh LR bật ngược khi quá total_steps)."""

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(denom)))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint_atomic(state: dict, path: Path) -> None:
    """Lưu checkpoint an toàn qua file tạm rồi replace để tránh hỏng file nếu bị ngắt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def save_json_atomic(data: object, path: Path) -> None:
    """Ghi JSON an toàn qua file tạm rồi replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def compute_oracle_sentiment_macro_f1(
    gold_labels: np.ndarray,
    sent_log_probs: np.ndarray,
) -> float:
    """Tính Sentiment Macro-F1 trên các ô có aspect thật trong gold (gold_labels > 0)."""
    mask = gold_labels > 0
    if not np.any(mask):
        return 0.0
    g = gold_labels[mask] - 1  # chuyển từ {1, 2, 3} -> {0, 1, 2}
    p = sent_log_probs[mask].argmax(axis=-1)

    f1s: list[float] = []
    for cls_idx in (0, 1, 2):
        if not np.any(g == cls_idx):
            continue
        tp = int(np.sum((g == cls_idx) & (p == cls_idx)))
        fp = int(np.sum((g != cls_idx) & (p == cls_idx)))
        fn = int(np.sum((g == cls_idx) & (p != cls_idx)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_accum_steps: int,
    max_grad_norm: float,
    epoch: int,
    total_epochs: int,
    show_progress: bool = True,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_samples = 0
    num_batches = len(loader)

    iterator = tqdm(
        loader,
        desc=f"Epoch {epoch}/{total_epochs} [train]",
        leave=False,
        disable=not show_progress,
    )
    for step_idx, batch in enumerate(iterator):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        # Số micro-batch thực tế trong cửa sổ tích lũy hiện tại (xử lý phần dư cuối epoch)
        window_start = (step_idx // grad_accum_steps) * grad_accum_steps
        window_end = min(window_start + grad_accum_steps, num_batches)
        steps_in_window = window_end - window_start

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out["loss"]

        loss_scaled = loss / steps_in_window
        if scaler.is_enabled():
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        bsz = input_ids.size(0)
        total_loss += float(loss.detach().item()) * bsz
        total_samples += bsz

        is_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == num_batches)
        if is_step:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if show_progress:
            iterator.set_postfix(loss=f"{total_loss / max(total_samples, 1):.4f}")

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    gold_df,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    show_progress: bool = False,
) -> tuple[float, dict[str, float], object]:
    """Đánh giá trên tập val, dùng đúng metric của evaluate.py."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_ids: list[str] = []
    all_preds: list[np.ndarray] = []
    all_sent_log_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    iterator = tqdm(loader, desc="Evaluating", leave=False, disable=not show_progress)
    for batch in iterator:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        bsz = input_ids.size(0)
        total_loss += float(out["loss"].detach().item()) * bsz
        total_samples += bsz

        joint_lp = out["joint_log_probs"].detach().cpu()
        sent_lp = (
            out["sent_log_probs"].detach().cpu()
            if "sent_log_probs" in out
            else joint_lp[:, :, 1:]
        )

        all_ids.extend(batch["ids"])
        all_preds.append(joint_lp.argmax(dim=-1).numpy())
        all_sent_log_probs.append(sent_lp.numpy())
        all_labels.append(batch["labels"].numpy())

    pred_ids = np.concatenate(all_preds, axis=0)
    sent_lp_np = np.concatenate(all_sent_log_probs, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)

    pred_df = preds_to_dataframe(all_ids, pred_ids)
    gold_aligned, pred_aligned = align(gold_df, pred_df)
    eval_res = compute_metrics(gold_aligned, pred_aligned)
    oracle_sent_f1 = compute_oracle_sentiment_macro_f1(labels_np, sent_lp_np)

    metrics = {
        **eval_res["overall"],
        "oracle_sentiment_macro_f1": oracle_sent_f1,
    }
    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, metrics, pred_df


def _capture_rng_state(device: torch.device) -> dict:
    state: dict = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict | None, device: torch.device) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and torch.cuda.is_available() and "cuda" in state:
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


def _resolve_resume_path(resume_arg: str | None, output_dir: Path) -> Path | None:
    if not resume_arg:
        return None
    if resume_arg == "auto":
        candidate = output_dir / "last_checkpoint.pt"
        return candidate if candidate.exists() else None
    path = Path(resume_arg)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint để resume: {path}")
    return path


def _validate_resume_checkpoint(ckpt: dict, args: argparse.Namespace) -> None:
    if "optimizer_state_dict" not in ckpt or "scheduler_state_dict" not in ckpt:
        raise ValueError(
            "Checkpoint thiếu optimizer_state_dict/scheduler_state_dict. "
            "Hãy truyền last_checkpoint.pt thay vì best_model.pt vào --resume."
        )
    ckpt_model = ckpt.get("model_type")
    if ckpt_model != args.model:
        raise ValueError(
            f"Checkpoint thuộc model '{ckpt_model}', không khớp với --model '{args.model}'."
        )
    cfg = ckpt.get("model_config", {})
    if cfg.get("backbone_name") != args.backbone:
        raise ValueError(
            f"Checkpoint dùng backbone '{cfg.get('backbone_name')}', "
            f"không khớp với --backbone '{args.backbone}'."
        )
    if cfg.get("backbone_revision") != args.backbone_revision:
        raise ValueError(
            f"Checkpoint dùng backbone_revision={cfg.get('backbone_revision')!r}, "
            f"không khớp với --backbone_revision={args.backbone_revision!r}."
        )
    if bool(cfg.get("use_raw_text", False)) != bool(args.raw_text):
        raise ValueError(
            f"Checkpoint dùng raw_text={cfg.get('use_raw_text')}, "
            f"không khớp với --raw_text={args.raw_text}."
        )
    if int(cfg.get("max_length", args.max_length)) != int(args.max_length):
        raise ValueError(
            f"Checkpoint dùng max_length={cfg.get('max_length')}, "
            f"không khớp với --max_length={args.max_length}."
        )
    if args.model == "bilstm":
        if (
            cfg.get("d_model") != args.d_model
            or cfg.get("embed_dim") != args.embed_dim
            or cfg.get("num_layers") != args.num_layers
        ):
            raise ValueError(
                f"Checkpoint BiLSTM dùng (embed_dim={cfg.get('embed_dim')}, "
                f"d_model={cfg.get('d_model')}, num_layers={cfg.get('num_layers')}), "
                f"không khớp với (--embed_dim={args.embed_dim}, --d_model={args.d_model}, --num_layers={args.num_layers})."
            )
    if args.model in ("m3", "m6"):
        if cfg.get("d_model") != args.d_model or cfg.get("num_heads") != args.num_heads:
            raise ValueError(
                f"Checkpoint dùng (d_model={cfg.get('d_model')}, num_heads={cfg.get('num_heads')}), "
                f"không khớp với (--d_model={args.d_model}, --num_heads={args.num_heads})."
            )


def run_training(
    args: argparse.Namespace,
    tokenizer=None,
    encoder_config=None,
    show_progress: bool = True,
) -> dict:
    """Chạy toàn bộ quá trình train + val + resume + early stopping."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp, amp_dtype, use_scaler = get_amp_settings(args.amp, device)

    run_name = default_run_name(args.model)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else get_path("models_dir") / run_name
    )
    pred_out = (
        Path(args.pred_out)
        if args.pred_out
        else get_path("predictions_dir") / f"pred_{run_name}_val.csv"
    )

    # Đọc và kiểm tra checkpoint resume TRƯỚC khi ghi đè thư mục output_dir
    resume_path = _resolve_resume_path(args.resume, output_dir)
    ckpt: dict | None = None
    if resume_path is not None:
        print(f"Đang đọc checkpoint resume: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        _validate_resume_checkpoint(ckpt, args)

    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, train_text_col = load_split_dataframe(
        "train", use_raw_text=args.raw_text, data_path=args.train_file
    )
    val_df, val_text_col = load_split_dataframe(
        "val", use_raw_text=args.raw_text, data_path=args.val_file
    )

    if tokenizer is None:
        tokenizer_kwargs = (
            {"revision": args.backbone_revision} if args.backbone_revision else {}
        )
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, **tokenizer_kwargs)

    collate_fn = make_collate_fn(tokenizer, max_length=args.max_length)
    train_ds = ABSADataset(train_df, text_col=train_text_col, has_labels=True)
    val_ds = ABSADataset(val_df, text_col=val_text_col, has_labels=True)

    pin_mem = device.type == "cuda"
    loader_extra = (
        {"persistent_workers": True, "prefetch_factor": 2} if args.num_workers > 0 else {}
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_fn,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_fn,
        **loader_extra,
    )

    vocab_size = (
        len(tokenizer)
        if hasattr(tokenizer, "__len__")
        else int(getattr(tokenizer, "vocab_size", 20481))
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    pad_token_id = 1 if pad_token_id is None else int(pad_token_id)

    model = build_model(
        model_type=args.model,
        backbone_name=args.backbone,
        backbone_revision=args.backbone_revision,
        num_aspects=len(ASPECTS),
        d_model=args.d_model,
        num_heads=args.num_heads,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        vocab_size=vocab_size,
        pad_token_id=pad_token_id,
        dropout=args.dropout,
        encoder_config=encoder_config,
    ).to(device)

    # Lưu tokenizer & encoder_config cục bộ để predict chạy được offline
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(output_dir / "tokenizer")
    if (
        hasattr(model, "encoder")
        and hasattr(model.encoder, "config")
        and hasattr(model.encoder.config, "save_pretrained")
    ):
        model.encoder.config.save_pretrained(output_dir / "encoder_config")

    model_config = {
        "backbone_name": args.backbone,
        "backbone_revision": args.backbone_revision,
        "num_aspects": len(ASPECTS),
        "d_model": args.d_model,
        "num_heads": args.num_heads,
        "embed_dim": args.embed_dim,
        "num_layers": args.num_layers,
        "vocab_size": vocab_size,
        "pad_token_id": pad_token_id,
        "dropout": args.dropout,
        "max_length": args.max_length,
        "use_raw_text": args.raw_text,
    }

    optimizer = build_optimizer(
        model, lr=args.lr, head_lr=args.head_lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum_steps))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = build_cosine_scheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_schedule = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "warmup_ratio": args.warmup_ratio,
        "lr": args.lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }

    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last_checkpoint.pt"
    history_path = output_dir / "history.json"

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    patience_counter = 0
    early_stopped = False
    history: list[dict] = []

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler.is_enabled() and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        prev_sched = ckpt.get("train_schedule", {})
        if prev_sched:
            for key, cur_val in (
                ("lr", args.lr),
                ("head_lr", args.head_lr),
                ("weight_decay", args.weight_decay),
                ("batch_size", args.batch_size),
                ("grad_accum_steps", args.grad_accum_steps),
            ):
                if key in prev_sched and prev_sched[key] != cur_val:
                    print(
                        f"CẢNH BÁO: --{key}={cur_val} khác với checkpoint ({prev_sched[key]}). "
                        "Optimizer state vẫn giữ lr/weight_decay cũ từ checkpoint."
                    )
            if (
                prev_sched.get("total_steps") != total_steps
                or prev_sched.get("warmup_steps") != warmup_steps
            ):
                print(
                    f"CẢNH BÁO: lịch cosine thay đổi (total_steps {prev_sched.get('total_steps')} "
                    f"-> {total_steps}); đang đồng bộ lại LR tại step {scheduler.last_epoch}."
                )
                synced_lrs = scheduler.get_lr()
                for group, new_lr in zip(optimizer.param_groups, synced_lrs):
                    group["lr"] = new_lr
                scheduler._last_lr = list(synced_lrs)

        best_score = float(ckpt.get("best_score", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        patience_counter = int(ckpt.get("patience_counter", 0))
        early_stopped = bool(ckpt.get("early_stopped", False))
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1
        _restore_rng_state(ckpt.get("rng_state"), device)

        if resume_path is not None and resume_path.parent != output_dir and not best_path.exists():
            src_best = resume_path.parent / "best_model.pt"
            if src_best.exists():
                shutil.copy2(src_best, best_path)

        print(
            f"Đã khôi phục epoch {ckpt['epoch']} | best_joint_micro_f1={best_score:.4f} "
            f"(epoch {best_epoch}) | patience={patience_counter}/{args.patience}"
        )
        del ckpt

    print(
        f"Model={args.model.upper()} | Backbone={args.backbone} | Device={device} "
        f"| AMP={amp_dtype if use_amp else 'off'} | Train={len(train_ds)} | Val={len(val_ds)}"
    )

    if args.patience > 0 and patience_counter >= args.patience:
        early_stopped = True
        print(
            f"Checkpoint đã đạt ngưỡng dừng sớm ở epoch {start_epoch - 1} "
            f"(patience {patience_counter}/{args.patience}). Bỏ qua train thêm."
        )
    elif start_epoch > args.epochs:
        print(
            f"Checkpoint đã chạy tới epoch {start_epoch - 1} (>= --epochs {args.epochs}). "
            "Bỏ qua train thêm."
        )
    else:
        early_stopped = False
        for epoch in range(start_epoch, args.epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                grad_accum_steps=args.grad_accum_steps,
                max_grad_norm=args.max_grad_norm,
                epoch=epoch,
                total_epochs=args.epochs,
                show_progress=show_progress,
            )
            val_loss, val_metrics, _ = evaluate_model(
                model=model,
                loader=val_loader,
                gold_df=val_df,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                show_progress=False,
            )

            val_score = float(val_metrics["joint_micro_f1"])
            improved = (best_epoch == 0) or (val_score > (best_score + args.min_delta))
            if improved:
                best_score = val_score
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint_atomic(
                    {
                        "model_type": args.model,
                        "model_config": model_config,
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "best_score": best_score,
                        "val_metrics": val_metrics,
                    },
                    best_path,
                )
            else:
                patience_counter += 1
                if args.patience > 0 and patience_counter >= args.patience:
                    early_stopped = True

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "joint_micro_f1": round(val_metrics["joint_micro_f1"], 6),
                "joint_macro_f1": round(val_metrics["joint_macro_f1"], 6),
                "aspect_micro_f1": round(val_metrics["aspect_micro_f1"], 6),
                "sentiment_macro_f1": round(val_metrics["sentiment_macro_f1"], 6),
                "oracle_sentiment_macro_f1": round(
                    val_metrics["oracle_sentiment_macro_f1"], 6
                ),
                "improved": improved,
            }
            history.append(record)

            if improved:
                status_msg = "  [BEST]"
            elif args.patience == 0:
                status_msg = "  (early stopping off)"
            else:
                status_msg = f"  (patience {patience_counter}/{args.patience})"

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"Joint-F1={val_metrics['joint_micro_f1']:.4f} | "
                f"Aspect-F1={val_metrics['aspect_micro_f1']:.4f} | "
                f"Oracle-Sent-F1={val_metrics['oracle_sentiment_macro_f1']:.4f}"
                + status_msg
            )

            save_checkpoint_atomic(
                {
                    "model_type": args.model,
                    "model_config": model_config,
                    "train_schedule": train_schedule,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                    "epoch": epoch,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "patience_counter": patience_counter,
                    "early_stopped": early_stopped,
                    "history": history,
                    "rng_state": _capture_rng_state(device),
                },
                last_path,
            )
            save_json_atomic(history, history_path)

            if early_stopped:
                print(
                    f"Early stopping kích hoạt tại epoch {epoch}. "
                    f"Model tốt nhất ở epoch {best_epoch} (Joint-F1={best_score:.4f})."
                )
                break

    # Đánh giá lại bằng best_model.pt và xuất file dự đoán trên tập val
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        if best_ckpt.get("model_type") != args.model:
            raise ValueError(
                f"{best_path} thuộc model '{best_ckpt.get('model_type')}', "
                f"không khớp với --model '{args.model}'."
            )
        model.load_state_dict(best_ckpt["model_state_dict"])
        del best_ckpt

    _, final_val_metrics, pred_df = evaluate_model(
        model=model,
        loader=val_loader,
        gold_df=val_df,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        show_progress=False,
    )

    if not args.no_save_pred:
        write_pred(pred_df, pred_out)
        print(f"\nĐã lưu dự đoán tập val tại: {pred_out}")
        print(
            f"Chấm điểm chuẩn bằng: python evaluate.py --gold data/processed/gold_val.csv "
            f"--pred {pred_out} --name {run_name}_val"
        )

    return {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "early_stopped": early_stopped,
        "history": history,
        "final_val_metrics": final_val_metrics,
        "best_model_path": str(best_path),
        "last_checkpoint_path": str(last_path),
        "pred_path": None if args.no_save_pred else str(pred_out),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện 4 model ABSA (BiLSTM, M1, M3, M6)")
    p.add_argument("--model", required=True, choices=["bilstm", "m1", "m3", "m6"], help="Kiến trúc model")
    p.add_argument("--backbone", default=DEFAULT_BACKBONE, help="Tên/đường dẫn checkpoint HF")
    p.add_argument(
        "--backbone_revision",
        default=get_setting("hf_backbone_revision") or None,
        help="Revision/tag của backbone BamiBERT; bỏ trống để dùng mặc định của Hub",
    )
    p.add_argument("--output_dir", default=None, help="Thư mục lưu checkpoint và history")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5, help="Learning rate cho BamiBERT backbone")
    p.add_argument("--head_lr", type=float, default=1e-4, help="Learning rate cho các module head")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--d_model", type=int, default=256, help="Hidden size cho BiLSTM, M3 và M6")
    p.add_argument("--num_heads", type=int, default=4, help="Số head cross-attention cho M3 và M6")
    p.add_argument("--embed_dim", type=int, default=256, help="Embedding size cho BiLSTM")
    p.add_argument("--num_layers", type=int, default=2, help="Số tầng LSTM cho BiLSTM")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5, help="Số epoch chờ trước khi early stopping (0 để tắt)")
    p.add_argument("--min_delta", type=float, default=1e-4, help="Mức tăng tối thiểu của Joint-F1")
    p.add_argument(
        "--resume",
        default=None,
        help="Truyền 'auto' để tự tìm last_checkpoint.pt hoặc truyền đường dẫn file checkpoint",
    )
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--raw_text", action="store_true", help="Dùng cột text gốc trong gold_*.csv")
    p.add_argument("--train_file", default=None, help="Tùy chọn: đường dẫn CSV train riêng")
    p.add_argument("--val_file", default=None, help="Tùy chọn: đường dẫn CSV val riêng")
    p.add_argument("--pred_out", default=None, help="Tùy chọn: file CSV dự đoán đầu ra trên val")
    p.add_argument("--no_save_pred", action="store_true", help="Không ghi file dự đoán sau khi train")
    args = p.parse_args(argv)

    if args.epochs < 1:
        p.error("--epochs phải >= 1")
    if args.grad_accum_steps < 1:
        p.error("--grad_accum_steps phải >= 1")
    if args.patience < 0:
        p.error("--patience phải >= 0")
    if args.num_layers < 1:
        p.error("--num_layers phải >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    setup_console()
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
