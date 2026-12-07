"""Verify that the portable training path preserves the original checkpoint schedule."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.competition import sob_reproduce_training as reproduction


def test_frozen_input_plan(tmp_path, monkeypatch):
    row = {"modality": "reasoning", "reasoning_effort": "high"}
    training = (json.dumps(row) + "\n").encode()
    digest = hashlib.sha256(training).hexdigest()
    proof = json.dumps(
        {
            "train_sha256": digest,
            **dict.fromkeys(
                ("official_eval_overlap", "general_eval_overlap", "development_overlap", "math_dev_overlap"), 0
            ),
        }
    ).encode()
    monkeypatch.setitem(reproduction.INPUT_SHA256, Path("train.jsonl"), digest)
    monkeypatch.setitem(reproduction.INPUT_SHA256, Path("proof.json"), hashlib.sha256(proof).hexdigest())
    monkeypatch.setattr(reproduction, "SOURCE_COUNTS", {("reasoning", "high"): 1})
    inputs = tmp_path / "dataset"
    inputs.mkdir()
    (inputs / "train.jsonl").write_bytes(training)
    (inputs / "proof.json").write_bytes(proof)
    reproduction.verify_dataset(inputs)

    (inputs / "train.jsonl").write_bytes(training + training)
    with pytest.raises(ValueError, match="frozen Gate 9c SHA-256"):
        reproduction.verify_dataset(inputs)


def test_checkpoint_74_requires_a_complete_148_step_run(tmp_path):
    for step in reproduction.CHECKPOINT_STEPS:
        (tmp_path / f"checkpoint-{step}").mkdir()
    selected = tmp_path / "checkpoint-74"
    (selected / "adapter_config.json").touch()
    (selected / "adapter_model.safetensors").touch()
    state = tmp_path / "checkpoint-148" / "trainer_state.json"
    state.write_text(json.dumps({"global_step": 74, "max_steps": 74}))
    with pytest.raises(ValueError, match="148-step schedule"):
        reproduction.verify_checkpoints(tmp_path)

    state.write_text(json.dumps({"global_step": 148, "max_steps": 148}))
    assert reproduction.verify_checkpoints(tmp_path) == selected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
