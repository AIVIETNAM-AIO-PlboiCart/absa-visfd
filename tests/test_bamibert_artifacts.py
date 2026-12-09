from pathlib import Path

import torch

from src.bamibert import artifacts


def test_resolve_hub_checkpoint_uses_model_subdirectory(monkeypatch, tmp_path):
    snapshot = tmp_path / "snapshot"
    checkpoint = snapshot / "bamibert_m6" / "best_model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return str(snapshot)

    monkeypatch.setattr(artifacts, "snapshot_download", fake_snapshot_download)

    result = artifacts.resolve_hub_checkpoint(
        repo_id="team/model",
        model_type="m6",
        revision="v1.0",
        token="hf_test",
    )

    assert result == checkpoint
    assert calls["repo_id"] == "team/model"
    assert calls["revision"] == "v1.0"
    assert calls["allow_patterns"] == ["bamibert_m6/**"]
    assert calls["max_workers"] == 1


def test_validate_finetuned_checkpoint_requires_project_metadata(tmp_path):
    checkpoint = Path(tmp_path) / "best_model.pt"
    torch.save(
        {
            "model_type": "m6",
            "model_config": {"backbone_name": "Qualcomm-AI-Research/BamiBERT"},
            "model_state_dict": {"head.weight": torch.ones(1)},
            "epoch": 7,
            "best_score": 0.84,
        },
        checkpoint,
    )

    info = artifacts.validate_finetuned_checkpoint(checkpoint)

    assert info["model_type"] == "m6"
    assert info["epoch"] == 7
    assert info["best_score"] == 0.84


def test_resolve_hub_checkpoint_rejects_unknown_model():
    try:
        artifacts.resolve_hub_checkpoint("team/model", "unknown")
    except ValueError as exc:
        assert "m6" in str(exc)
    else:
        raise AssertionError("unknown model type should fail")
