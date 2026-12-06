"""Exercise the release-format adapter fold without loading a full checkpoint."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.competition.sob_training_export import RELEASE_PROJECTIONS, export_checkpoint


def write_adapter(path: Path, variants: dict) -> None:
    path.mkdir()
    stem = "base_model.model.model.language_model.layers.0.self_attn"
    values = {
        f"{stem}.{name}.linear.lora_{side}.weight": matrix
        for name in RELEASE_PROJECTIONS
        for side, matrix in (
            ("A", torch.tensor([[1.0, 2.0, 3.0]])),
            ("B", torch.tensor([[0.25], [-0.25]])),
        )
    }
    save_file(values, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 2, **variants}))


def write_base(path: Path) -> dict:
    path.mkdir()
    tensors = {
        f"model.llm.layers.0.attn.{name}.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
        for name in RELEASE_PROJECTIONS.values()
    }
    tensors["model.llm.layers.0.mlp.experts.w13_weight"] = torch.arange(11, dtype=torch.uint8)
    save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "text_config": {"num_hidden_layers": 1, "loop_config": {"num_passes": 3}},
                "quantization_config": {"quant_method": "modelopt"},
            }
        )
    )
    save_file({"draft": torch.tensor([9])}, path / "mtp.safetensors")
    return tensors


def test_selected_adapter_folds_into_quantized_release_without_changing_other_tensors(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    tensors = write_base(base)
    write_adapter(adapter, {})
    output = tmp_path / "selected"
    proof = export_checkpoint(base, adapter, output)
    saved = load_file(output / "model.safetensors")
    assert saved.keys() == tensors.keys()
    delta = torch.tensor([[0.5, 1.0, 1.5], [-0.5, -1.0, -1.5]])
    for name, value in tensors.items():
        expected = (value.float() + delta).bfloat16() if ".attn." in name else value
        torch.testing.assert_close(saved[name], expected, rtol=0, atol=0)
        torch.testing.assert_close(load_file(base / "model.safetensors")[name], value, rtol=0, atol=0)
    assert proof["shards"]["model.safetensors"]["changed_elements"] == 30
    for name in ("mtp.safetensors", "config.json", "model.safetensors.index.json"):
        assert (output / name).read_bytes() == (base / name).read_bytes()


def test_unsupported_peft_variant_does_not_create_artifact(tmp_path):
    base, adapter, output = (tmp_path / name for name in ("base", "adapter", "output"))
    write_base(base)
    write_adapter(adapter, {"use_dora": True})
    with pytest.raises(ValueError, match="bias-free standard LoRA"):
        export_checkpoint(base, adapter, output)
    assert not output.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
