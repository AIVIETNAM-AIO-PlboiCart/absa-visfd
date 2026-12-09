"""Dataset, collator và chuyển đổi nhãn/dự đoán cho BamiBERT ABSA."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.common.config import get_path, get_setting
from src.common.io import FormatError, read_gold
from src.common.labels import ASPECTS, NONE, PRED_COLUMNS, SENTIMENTS
from src.preprocessing import preprocess_dataframe, read_preprocessed

DEFAULT_BACKBONE = get_setting("hf_backbone", "Qualcomm-AI-Research/BamiBERT")

# 0: none, 1: positive, 2: negative, 3: neutral
LABEL2ID: dict[str, int] = {
    NONE: 0,
    SENTIMENTS[0]: 1,
    SENTIMENTS[1]: 2,
    SENTIMENTS[2]: 3,
}
ID2LABEL: dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}


def load_split_dataframe(
    split: str,
    use_raw_text: bool = False,
    data_path: str | Path | None = None,
    require_labels: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Đọc dữ liệu split (train/val/test) và trả về (df, tên_cột_văn_bản)."""
    if data_path is not None:
        path = Path(data_path)
        header = pd.read_csv(path, nrows=0, encoding="utf-8").columns.tolist()

        if require_labels:
            if "text_norm" in header:
                df = read_preprocessed(path)
                text_col = "text" if use_raw_text else "text_norm"
            else:
                df = read_gold(path)
                if use_raw_text:
                    text_col = "text"
                else:
                    df = preprocess_dataframe(df)
                    text_col = "text_norm"
            return df, text_col

        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
        if "id" not in df.columns:
            raise FormatError(f"{path}: thiếu cột 'id'")
        if df["id"].duplicated().any():
            dups = df.loc[df["id"].duplicated(), "id"].tolist()[:5]
            raise FormatError(f"{path}: id bị trùng, ví dụ {dups}")

        if use_raw_text:
            if "text" not in df.columns:
                raise FormatError(f"{path}: thiếu cột 'text'")
            return df, "text"

        if "text_norm" in df.columns:
            return df, "text_norm"
        if "text" not in df.columns:
            raise FormatError(f"{path}: thiếu cột 'text' hoặc 'text_norm'")
        df = preprocess_dataframe(df)
        return df, "text_norm"

    processed_dir = get_path("processed_dir")
    if use_raw_text:
        path = processed_dir / f"gold_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {path}. Hãy chạy: python scripts/download_data.py"
            )
        return read_gold(path), "text"

    path = processed_dir / "preprocessed" / f"preprocessed_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy: "
            "python scripts/download_data.py && python -m src.preprocessing "
            "(hoặc truyền --raw_text để đọc trực tiếp từ gold_*.csv)."
        )
    return read_preprocessed(path), "text_norm"


class ABSADataset(Dataset):
    """Dataset PyTorch cho 10 khía cạnh của UIT-ViSFD."""

    def __init__(self, df: pd.DataFrame, text_col: str, has_labels: bool = True) -> None:
        self.ids = df["id"].astype(str).tolist()
        self.texts = df[text_col].fillna("").astype(str).tolist()

        if has_labels:
            label_cols = []
            for aspect in ASPECTS:
                mapped = df[aspect].map(LABEL2ID)
                if mapped.isna().any():
                    bad_vals = df.loc[mapped.isna(), aspect].unique().tolist()[:5]
                    raise ValueError(
                        f"Cột {aspect} chứa nhãn không hợp lệ hoặc NaN: {bad_vals}"
                    )
                label_cols.append(mapped.to_numpy(dtype=np.int64))
            self.labels: np.ndarray | None = np.stack(label_cols, axis=1)  # (N, 10)
        else:
            self.labels = None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        item = {"id": self.ids[idx], "text": self.texts[idx]}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class ABSACollator:
    """Collator top-level (pickle được trên Windows/macOS với num_workers > 0)."""

    def __init__(self, tokenizer, max_length: int = 256) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict]) -> dict:
        if not batch:
            raise ValueError("Batch rỗng không thể collate.")
        ids = [item["id"] for item in batch]
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        out = {
            "ids": ids,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }
        if "labels" in batch[0]:
            labels = np.stack([item["labels"] for item in batch], axis=0)
            out["labels"] = torch.tensor(labels, dtype=torch.long)
        return out


def make_collate_fn(tokenizer, max_length: int = 256) -> ABSACollator:
    """Tạo collator tokenize và padding động theo từng batch."""
    return ABSACollator(tokenizer=tokenizer, max_length=max_length)


def preds_to_dataframe(ids: list[str], pred_ids: np.ndarray) -> pd.DataFrame:
    """Chuyển mảng dự đoán (N, 10) thành DataFrame đúng format PRED_COLUMNS."""
    pred_ids = np.asarray(pred_ids)
    if pred_ids.shape != (len(ids), len(ASPECTS)):
        raise ValueError(
            f"Shape dự đoán không hợp lệ: {pred_ids.shape}, kỳ vọng ({len(ids)}, {len(ASPECTS)})"
        )
    data: dict[str, list[str]] = {"id": list(ids)}
    for col_idx, aspect in enumerate(ASPECTS):
        data[aspect] = [ID2LABEL[int(val)] for val in pred_ids[:, col_idx]]
    return pd.DataFrame(data, columns=PRED_COLUMNS)
