"""Bake audited SOB rows and train Mini's attention adapters with Halo SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from gate3b_bake import bake_training_rows
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, GenerationConfig

from halo.data.preprocessed.metadata import PreprocessingConfig, is_preprocessed_dataset

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def emit(kind: str, **fields) -> None:
    print("GATE9B_TRAIN " + json.dumps({"kind": kind, **fields}, allow_nan=False), flush=True)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_recipe(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if (config["model_name_or_path"], config["model_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("The recipe must name the pinned stock Mini release.")
    return config


def verify_base(checkpoint: Path) -> None:
    config = json.loads((checkpoint / "config.json").read_text())
    if config["text_config"]["loop_config"]["num_passes"] != 3:
        raise ValueError("The checkpoint must retain Mini's three passes.")


def bake(rows_path: Path, proof_path: Path, baked: Path, base: Path, recipe: dict) -> None:
    started = time.monotonic()
    verify_base(base)
    proof = json.loads(proof_path.read_text())
    training_digest = sha256(rows_path)
    if proof["train_sha256"] != training_digest or any(
        proof[field] != 0 for field in ("official_eval_overlap", "development_overlap", "general_eval_overlap")
    ):
        raise ValueError("Train data must match the split proof with zero recorded overlap.")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.pad_token = recipe["pad_token"]
    tokenizer.padding_side = "right"
    generation = GenerationConfig.from_pretrained(base, local_files_only=True)
    eos = generation.eos_token_id
    eos_ids = frozenset(eos if isinstance(eos, list) else [eos])
    config = PreprocessingConfig(
        model_name_or_path=MODEL_ID,
        max_length=recipe["max_length"],
        conversation_field=recipe["conversation_field"],
        reasoning_effort_field=recipe["reasoning_effort_field"],
        train_on_completions_only=True,
        assistant_message_template=recipe["assistant_message_template"],
        pack_sequences=True,
        pad_token=recipe["pad_token"],
        num_proc=recipe["dataset_num_proc"],
    )
    with rows_path.open() as handle:
        rows = (json.loads(line) for line in handle if line.strip())
        counts = bake_training_rows(rows, baked, tokenizer=tokenizer, config=config, eos_token_ids=eos_ids)
    if counts["training_rows"] != proof["training_rows"] or counts["row_tokens"] != proof["training_tokens"]:
        raise RuntimeError("The in-image native bake differs from the audited row count or token count.")
    metadata = {"training_sha256": training_digest, "split_proof_sha256": sha256(proof_path), **counts}
    (baked / "sob_bake.json").write_text(json.dumps(metadata, indent=2) + "\n")
    emit("baked", **metadata, seconds=time.monotonic() - started)


def train(output: Path, baked: Path, halo_root: Path, recipe: dict, max_steps: int | None) -> None:
    if output.exists():
        raise FileExistsError(output)
    if not is_preprocessed_dataset(str(baked)) or not (baked / "sob_bake.json").is_file():
        raise ValueError("Pass the audited SOB rows through the stamped bake phase first.")
    baked_metadata = json.loads((baked / "sob_bake.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    run_config = {**recipe, "dataset": str(baked), "output_dir": str(output)}
    if max_steps is not None:
        run_config["max_steps"] = max_steps
    started = time.monotonic()
    emit("sft_start", **baked_metadata)
    with TemporaryDirectory(prefix=".sob-run-", dir=output.parent) as temporary:
        resolved = Path(temporary) / "resolved.yaml"
        resolved.write_text(yaml.safe_dump(run_config, sort_keys=False))
        subprocess.run([sys.executable, "scripts/training/sft.py", str(resolved)], cwd=halo_root, check=True)
        shutil.copyfile(resolved, output / resolved.name)
    adapters = sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
    if len(adapters) < 2 or any(not (path / "adapter_model.safetensors").is_file() for path in adapters):
        raise RuntimeError("The run must supply at least two complete LoRA checkpoints for dev selection.")
    state = json.loads((adapters[-1] / "trainer_state.json").read_text())
    if state["global_step"] != state["max_steps"]:
        raise RuntimeError("Halo SFT stopped short of the planned optimizer steps.")
    emit(
        "sft_complete",
        steps=state["global_step"],
        epoch=state["epoch"],
        checkpoints=[path.name for path in adapters],
        seconds=time.monotonic() - started,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baked", type=Path, required=True)
    sub = parser.add_subparsers(dest="phase", required=True)
    prepare = sub.add_parser("bake")
    prepare.add_argument("--train-rows", type=Path, required=True)
    prepare.add_argument("--proof", type=Path, required=True)
    prepare.add_argument("--base", type=Path)
    fit = sub.add_parser("train")
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument("--halo-root", type=Path, default=Path.cwd())
    fit.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    recipe = load_recipe(args.config)
    baked = args.baked.resolve()
    if args.phase == "bake":
        base = args.base or Path(
            snapshot_download(MODEL_ID, revision=MODEL_REVISION, token=False, ignore_patterns=["*.safetensors"])
        )
        bake(args.train_rows, args.proof, baked, base, recipe)
    else:
        train(args.output_dir.resolve(), baked, args.halo_root.resolve(), recipe, args.max_steps)


if __name__ == "__main__":
    main()
