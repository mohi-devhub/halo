"""Fold an attention LoRA into the release-format Mini checkpoint for vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

RELEASE_PROJECTIONS = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "relative_position_bias": "wr_du",
    "o_proj": "wo_ud",
}
ADAPTER_KEY = re.compile(
    r"base_model\.model\.(?:model\.)?(?:language_model\.)?layers\.(\d+)\.self_attn\."
    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear\.lora_([AB])\.weight"
)
COPY_BLOCK = 8 << 20


def load_deltas(adapter: Path, layers: int) -> tuple[dict[str, dict[str, torch.Tensor]], float]:
    config = json.loads((adapter / "adapter_config.json").read_text())
    incompatible = (
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "lora_bias",
        "modules_to_save",
        "rank_pattern",
        "alpha_pattern",
    )
    if (
        config["peft_type"] != "LORA"
        or config.get("bias", "none") != "none"
        or any(config.get(field) for field in incompatible)
    ):
        raise ValueError("This fold requires bias-free standard LoRA with uniform rank and alpha.")
    matrices: dict[str, dict[str, torch.Tensor]] = {}
    weights = load_file(adapter / "adapter_model.safetensors", device="cpu")
    for name, value in weights.items():
        match = ADAPTER_KEY.fullmatch(name)
        if match is None:
            raise ValueError(f"Unsupported adapter key {name}.")
        layer, projection, side = match.groups()
        name = f"model.llm.layers.{layer}.attn.{RELEASE_PROJECTIONS[projection]}.weight"
        matrices.setdefault(name, {})[side] = value

    expected = {
        f"model.llm.layers.{layer}.attn.{projection}.weight"
        for layer in range(layers)
        for projection in RELEASE_PROJECTIONS.values()
    }
    if matrices.keys() != expected:
        raise ValueError("The adapter must cover exactly the five attention projections on each text layer.")
    rank = config["r"]
    if rank < 1 or config["lora_alpha"] <= 0:
        raise ValueError("LoRA rank and alpha must both be positive.")
    for name, pair in matrices.items():
        if pair.keys() != {"A", "B"} or pair["A"].ndim != 2 or pair["B"].ndim != 2:
            raise ValueError(f"{name} requires one pair of rank-two A/B matrices.")
        if pair["A"].shape[0] != rank or pair["B"].shape[1] != rank:
            raise ValueError(f"{name} does not have the adapter's declared rank.")
    return matrices, config["lora_alpha"] / rank


def safetensor_index(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        if size > 100_000_000 or size < 2:
            raise ValueError(f"Unexpected safetensors header size in {path}.")
        header = json.loads(handle.read(size))
    return size + 8, header


def unchanged_hash(path: Path, changed: list[tuple[int, int]]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        position = 0
        for start, stop in [*changed, (path.stat().st_size, path.stat().st_size)]:
            if start < position or stop < start:
                raise ValueError("Attention tensor offsets must be ordered and disjoint.")
            while position < start:
                block = handle.read(min(start - position, COPY_BLOCK))
                if not block:
                    raise ValueError("Unexpected EOF while checking untouched checkpoint bytes.")
                digest.update(block)
                position += len(block)
            handle.seek(stop)
            position = stop
    return digest.hexdigest()


def fold_shard(source: Path, destination: Path, matrices: dict, scale: float) -> dict:
    offset, header = safetensor_index(source)
    changed = []
    for name, pair in matrices.items():
        tensor = header[name]
        expected = [pair["B"].shape[0], pair["A"].shape[1]]
        if tensor["dtype"] != "BF16" or tensor["shape"] != expected:
            raise ValueError(f"{name} must be the release's BF16 linear weight with shape {expected}.")
        left, right = tensor["data_offsets"]
        if right - left != 2 * expected[0] * expected[1] or offset + right > source.stat().st_size:
            raise ValueError(f"{name} has invalid safetensors byte bounds.")
        changed.append((offset + left, offset + right, name))
    changed.sort()
    bounds = [(left, right) for left, right, _ in changed]
    before = unchanged_hash(source, bounds)
    nonzero = 0
    with destination.open("r+b") as handle:
        for left, right, name in changed:
            pair = matrices[name]
            handle.seek(left)
            base = torch.frombuffer(bytearray(handle.read(right - left)), dtype=torch.bfloat16).reshape(
                header[name]["shape"]
            )
            delta = (pair["B"].float() @ pair["A"].float()) * scale
            folded = (base.float() + delta).to(torch.bfloat16)
            if not torch.isfinite(folded).all():
                raise FloatingPointError(f"LoRA fold made {name} non-finite.")
            nonzero += int((folded != base).sum().item())
            handle.seek(left)
            handle.write(folded.contiguous().view(torch.uint8).numpy().tobytes())
    after = unchanged_hash(destination, bounds)
    if before != after:
        raise RuntimeError("The safetensors header or untargeted checkpoint bytes changed.")
    return {"untouched_sha256": after, "changed_elements": nonzero, "targeted_tensors": list(matrices)}


def export_checkpoint(base: Path, adapter: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    base, output = base.resolve(), output.resolve()
    if output.is_relative_to(base):
        raise ValueError("Write the folded checkpoint outside its source directory.")
    config = json.loads((base / "config.json").read_text())
    text = config["text_config"]
    if text["loop_config"]["num_passes"] != 3 or not (
        config.get("quantization_config") or text.get("quantization_config")
    ):
        raise ValueError("The source must be a three-pass release-format quantized Mini checkpoint.")
    matrices, scale = load_deltas(adapter, text["num_hidden_layers"])
    manifest_path = base / "model.safetensors.index.json"
    weight_map = json.loads(manifest_path.read_text())["weight_map"]
    by_shard = {}
    for name, pair in matrices.items():
        shard = weight_map[name]
        if Path(shard).name != shard:
            raise ValueError("Checkpoint shard names must be basenames.")
        by_shard.setdefault(shard, {})[name] = pair
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sob-fold-", dir=output.parent) as temp:
        working = Path(temp) / "checkpoint"
        shutil.copytree(base, working, ignore=shutil.ignore_patterns(".eval_results", "sob_fold.json"))
        proof = {
            "adapter": adapter.name,
            "shards": {
                shard: fold_shard(base / shard, working / shard, weights, scale)
                for shard, weights in sorted(by_shard.items())
            },
        }
        if not sum(shard["changed_elements"] for shard in proof["shards"].values()):
            raise ValueError("The selected adapter changed no weight elements.")
        (working / "sob_fold.json").write_text(json.dumps(proof, indent=2) + "\n")
        working.rename(output)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    print(json.dumps(export_checkpoint(args.base, args.adapter, args.output)))


if __name__ == "__main__":
    main()
