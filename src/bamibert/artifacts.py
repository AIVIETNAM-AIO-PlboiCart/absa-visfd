"""Download and validate fine-tuned ABSA artifacts from Hugging Face Hub."""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


REMOTE_MODEL_DIRS = {
    "bilstm": "bilstm",
    "m1": "bamibert_m1",
    "m3": "bamibert_m3",
    "m6": "bamibert_m6",
}

REQUIRED_CHECKPOINT_KEYS = {
    "model_type",
    "model_config",
    "model_state_dict",
}


def resolve_hub_checkpoint(
    repo_id: str,
    model_type: str,
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download one model artifact and return its local ``best_model.pt`` path.

    The Hub repository stores each model in its own directory.  Restricting the
    snapshot to that directory avoids downloading the other model checkpoints.
    ``revision=None`` intentionally follows the Hub default branch; production
    runs should pass a tag such as ``v1.0`` for reproducibility.
    """
    if model_type not in REMOTE_MODEL_DIRS:
        choices = ", ".join(sorted(REMOTE_MODEL_DIRS))
        raise ValueError(f"Model remote không hợp lệ: {model_type!r}; chọn một trong {choices}")

    model_dir = REMOTE_MODEL_DIRS[model_type]
    snapshot_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            token=token or os.environ.get("HF_TOKEN"),
            cache_dir=str(cache_dir) if cache_dir else None,
            allow_patterns=[f"{model_dir}/**"],
            max_workers=1,
        )
    )
    checkpoint = snapshot_dir / model_dir / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Hub repo {repo_id!r} không có {model_dir}/best_model.pt ở revision {revision or 'main'}"
        )
    return checkpoint


def validate_finetuned_checkpoint(checkpoint: Path) -> dict:
    """Validate the project checkpoint envelope without loading model weights."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint không phải dict PyTorch: {checkpoint}")
    missing = REQUIRED_CHECKPOINT_KEYS.difference(state)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Checkpoint thiếu metadata của model fine-tune: {missing_text}")
    if not isinstance(state["model_state_dict"], dict) or not state["model_state_dict"]:
        raise ValueError("Checkpoint có model_state_dict rỗng hoặc sai kiểu")
    return {
        "model_type": state["model_type"],
        "epoch": state.get("epoch"),
        "best_score": state.get("best_score"),
        "keys": sorted(state.keys()),
    }


def load_tokenizer(source: str | Path, revision: str | None = None):
    """Load a tokenizer, with a fallback for BamiBERT's exported BPE JSON.

    Some BamiBERT exports declare ``XLMRobertaTokenizer`` while their
    ``tokenizer.json`` contains a valid BPE vocabulary.  Recent Transformers
    versions try to feed that dictionary to the Unigram loader and fail.  The
    raw ``tokenizers`` JSON is still usable, so wrap it in a fast tokenizer when
    the standard AutoTokenizer path raises the compatibility error.
    """
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    kwargs = {"revision": revision} if revision and not isinstance(source, Path) else {}
    try:
        return AutoTokenizer.from_pretrained(source, **kwargs)
    except (TypeError, ValueError, OSError) as original_error:
        source_path = Path(source)
        tokenizer_json = source_path / "tokenizer.json"
        if not tokenizer_json.is_file():
            raise original_error

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_json))
        special_tokens: dict[str, object] = {}
        special_map_path = source_path / "special_tokens_map.json"
        if special_map_path.is_file():
            special_map = json.loads(special_map_path.read_text(encoding="utf-8"))
            for name, value in special_map.items():
                if isinstance(value, dict) and "content" in value:
                    special_tokens[name] = value["content"]
                elif isinstance(value, (str, list)):
                    special_tokens[name] = value
        try:
            return PreTrainedTokenizerFast(tokenizer_object=tokenizer, **special_tokens)
        except Exception:
            raise original_error
