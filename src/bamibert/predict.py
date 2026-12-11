"""Script suy luận từ checkpoint BamiBERT ABSA (M1, M3, M6) và xuất file pred đúng format.

Ví dụ chạy prediction cuối:
    python -m src.bamibert.predict --checkpoint models/bamibert_m1/best_model.pt --split test
    python -m src.bamibert.predict --repo_id absa-visfd-team/bamibert-absa-visfd --model m6 --split test
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig

from src.common.config import get_path, get_setting, get_secret
from src.common.console import setup_console
from src.common.io import write_pred
from src.common.labels import ASPECTS
from src.bamibert.dataset import (
    DEFAULT_BACKBONE,
    ABSADataset,
    load_split_dataframe,
    make_collate_fn,
    preds_to_dataframe,
)
from src.bamibert.artifacts import (
    load_tokenizer,
    resolve_hub_checkpoint,
    validate_finetuned_checkpoint,
)
from src.bamibert.models import build_model
from src.bamibert.train import default_run_name, get_amp_settings


@torch.no_grad()
def predict_dataframe(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    show_progress: bool = True,
):
    model.eval()
    all_ids: list[str] = []
    all_preds: list[np.ndarray] = []

    iterator = tqdm(loader, desc="Predicting", leave=False, disable=not show_progress)
    for batch in iterator:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=None)

        pred_batch = out["joint_log_probs"].detach().cpu().argmax(dim=-1).numpy()
        all_ids.extend(batch["ids"])
        all_preds.append(pred_batch)

    pred_ids = np.concatenate(all_preds, axis=0)
    return preds_to_dataframe(all_ids, pred_ids)


def run_prediction(
    args: argparse.Namespace,
    tokenizer=None,
    encoder_config=None,
    show_progress: bool = True,
):
    repo_id = args.repo_id or get_setting("hf_model_repo")
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")
    else:
        if not repo_id:
            raise ValueError("Cần --checkpoint hoặc cấu hình hf_model_repo để tải model từ Hugging Face")
        ckpt_path = resolve_hub_checkpoint(
            repo_id=repo_id,
            model_type=args.model,
            revision=args.revision,
            token=get_secret("HF_TOKEN") if os.environ.get("HF_TOKEN") else None,
        )
        print(
            f"Đã tải checkpoint fine-tune từ {repo_id}@{args.revision or 'main'}: {ckpt_path}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, _ = get_amp_settings(args.amp, device)

    checkpoint_info = validate_finetuned_checkpoint(ckpt_path)
    print(
        "Đã xác nhận checkpoint fine-tune: "
        f"model_type={checkpoint_info['model_type']}, "
        f"epoch={checkpoint_info['epoch']}, best_score={checkpoint_info['best_score']}"
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = ckpt["model_type"]
    cfg = ckpt.get("model_config", {})
    backbone_name = cfg.get("backbone_name", DEFAULT_BACKBONE)
    backbone_revision = cfg.get("backbone_revision")
    num_aspects = int(cfg.get("num_aspects", len(ASPECTS)))
    d_model = int(cfg.get("d_model", 256))
    num_heads = int(cfg.get("num_heads", 4))
    embed_dim = int(cfg.get("embed_dim", 256))
    num_layers = int(cfg.get("num_layers", 2))
    vocab_size = int(cfg.get("vocab_size", 20481))
    pad_token_id = int(cfg.get("pad_token_id", 1))
    dropout = float(cfg.get("dropout", 0.1))
    max_length = int(args.max_length or cfg.get("max_length", 256))
    use_raw_text = (
        bool(cfg.get("use_raw_text", False))
        if args.raw_text is None
        else bool(args.raw_text)
    )

    if tokenizer is None:
        local_tok_dir = ckpt_path.parent / "tokenizer"
        tok_source = local_tok_dir if local_tok_dir.exists() else backbone_name
        tokenizer_kwargs = (
            {"revision": backbone_revision}
            if backbone_revision and tok_source == backbone_name
            else {}
        )
        tokenizer = load_tokenizer(tok_source, revision=tokenizer_kwargs.get("revision"))

    if model_type != "bilstm" and encoder_config is None:
        local_cfg_dir = ckpt_path.parent / "encoder_config"
        cfg_source = local_cfg_dir if local_cfg_dir.exists() else backbone_name
        config_kwargs = (
            {"revision": backbone_revision}
            if backbone_revision and cfg_source == backbone_name
            else {}
        )
        encoder_config = AutoConfig.from_pretrained(cfg_source, **config_kwargs)

    model = build_model(
        model_type=model_type,
        backbone_name=backbone_name,
        backbone_revision=backbone_revision,
        num_aspects=num_aspects,
        d_model=d_model,
        num_heads=num_heads,
        embed_dim=embed_dim,
        num_layers=num_layers,
        vocab_size=vocab_size,
        pad_token_id=pad_token_id,
        dropout=dropout,
        encoder_config=encoder_config,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    del ckpt

    df, text_col = load_split_dataframe(
        split=args.split,
        use_raw_text=use_raw_text,
        data_path=args.input_file,
        require_labels=False,
    )
    dataset = ABSADataset(df, text_col=text_col, has_labels=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer, max_length=max_length),
    )

    pred_df = predict_dataframe(
        model=model,
        loader=loader,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        show_progress=show_progress,
    )

    run_name = default_run_name(model_type)
    output_path = (
        Path(args.output)
        if args.output
        else get_path("predictions_dir") / f"pred_{run_name}_{args.split}.csv"
    )
    write_pred(pred_df, output_path)
    print(f"Đã ghi {len(pred_df)} dự đoán -> {output_path}")
    return pred_df, output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chạy suy luận từ checkpoint BamiBERT ABSA")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", default=None, help="Đường dẫn tới best_model.pt hoặc last_checkpoint.pt")
    source.add_argument("--repo_id", default=None, help="Repo model trên Hugging Face; mặc định đọc hf_model_repo")
    p.add_argument("--revision", default=get_setting("hf_model_revision"), help="Tag/commit HF; mặc định đọc hf_model_revision")
    p.add_argument("--model", choices=["bilstm", "m1", "m3", "m6"], default="m6", help="Model trong repo HF")
    p.add_argument("--split", default="test", choices=["val", "test"], help="Split cần dự đoán; mặc định là test")
    p.add_argument("--input_file", default=None, help="Tùy chọn: file CSV đầu vào riêng")
    p.add_argument("--output", default=None, help="File CSV đầu ra (mặc định predictions/pred_bamibert_<model>_<split>.csv)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument(
        "--raw_text",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Ép dùng (--raw_text) hoặc không dùng (--no-raw_text) cột text gốc; mặc định theo checkpoint",
    )
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    setup_console()
    args = parse_args(argv)
    run_prediction(args)


if __name__ == "__main__":
    main()
