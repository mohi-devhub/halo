"""Prepare the frozen Gate 9c mix and reproduce its original Halo SFT run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DATASET = "achu-mohith/inkling-mini-sob-gate9c-data"
RECIPE = Path("configs/competition/inkling_mini_sob_lora.yaml")
WRAPPER = Path("scripts/competition/sob_training.py")
INPUT_SHA256 = {
    RECIPE: "b5ec9aa76b7f443819815a4d2f3209cbca74a70fe6ff41047c6cccfc4f0e0aed",
    WRAPPER: "31aeb04c7de6872b17d422aeeee02a0fdc5c07baa92d223d3b9145f3d9993ddd",
    Path("train.jsonl"): "800f160cdd86f3f672545d209691e8f96b4aacf529f855ff1b27eee7624b7d9e",
    Path("proof.json"): "2b27c099c1d558c400adff4fcb51be30a7800dcf580916680a2d3f4b4b1f1be4",
}
ORIGINAL_PROOF_SHA256 = "d7f8c93873f9e22c4c8f4f65bac7dfecaccebd332e3e0403c0934a3b6801ba31"
SOURCE_COUNTS = {("text", "none"): 1941, ("reasoning", "high"): 1059, ("general", "low"): 529}
BAKE_COUNTS = {
    "training_rows": 3529,
    "packed_rows": 1180,
    "row_tokens": 4538363,
    "reasoning_rows": 1059,
    "reasoning_tokens": 145090,
    "supervised_tokens": 416324,
    "max_row_tokens": 4070,
}
CHECKPOINT_STEPS = (37, 74, 111, 148)
EVAL_STEP = 74


def verify_sha256(path: Path, expected: set[str]) -> None:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest not in expected:
        raise ValueError(f"{path.name} does not match the frozen Gate 9c SHA-256.")


def verify_dataset(directory: Path) -> None:
    for name in (Path("train.jsonl"), Path("proof.json")):
        expected = {INPUT_SHA256[name]}
        if name.name == "proof.json":
            expected.add(ORIGINAL_PROOF_SHA256)
        verify_sha256(directory / name, expected)
    proof = json.loads((directory / "proof.json").read_text(encoding="utf-8"))
    if proof["train_sha256"] != INPUT_SHA256[Path("train.jsonl")] or any(
        proof[key] != 0
        for key in ("official_eval_overlap", "general_eval_overlap", "development_overlap", "math_dev_overlap")
    ):
        raise ValueError("The training set must carry the frozen proof of zero overlap.")
    with (directory / "train.jsonl").open(encoding="utf-8") as handle:
        rows = (json.loads(line) for line in handle)
        counts = Counter((row["modality"], row["reasoning_effort"]) for row in rows)
    if counts != SOURCE_COUNTS:
        raise ValueError("The dataset does not have the frozen source and effort counts.")


def download_dataset(directory: Path) -> None:
    with TemporaryDirectory(prefix=".gate9c-data-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        for name in ("train.jsonl", "proof.json"):
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/main/{name}"
            with urlopen(url, timeout=90) as source, (staged / name).open("wb") as destination:
                shutil.copyfileobj(source, destination)
        verify_dataset(staged)
        staged.rename(directory)


def verify_bake(baked: Path) -> None:
    metadata = json.loads((baked / "sob_bake.json").read_text(encoding="utf-8"))
    if any(metadata[key] != value for key, value in BAKE_COUNTS.items()) or (
        metadata["training_sha256"] != INPUT_SHA256[Path("train.jsonl")]
        or metadata["split_proof_sha256"] not in {INPUT_SHA256[Path("proof.json")], ORIGINAL_PROOF_SHA256}
    ):
        raise ValueError("The Halo bake does not match the frozen Gate 9c example and token counts.")


def verify_checkpoints(output: Path) -> Path:
    steps = tuple(sorted(int(path.name.split("-")[-1]) for path in output.glob("checkpoint-*")))
    if steps != CHECKPOINT_STEPS:
        raise ValueError(f"The rerun must save the original four checkpoints at {CHECKPOINT_STEPS}.")
    last = CHECKPOINT_STEPS[-1]
    state = json.loads((output / f"checkpoint-{last}" / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] != last or state["max_steps"] != last:
        raise ValueError(f"The run did not complete the original {last}-step schedule.")
    selected = output / f"checkpoint-{EVAL_STEP}"
    if not all((selected / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")):
        raise FileNotFoundError("The reported checkpoint-74 adapter is missing.")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Writable directory outside the checkout.")
    parser.add_argument("--dataset-dir", type=Path, help="Use locally staged train.jsonl and proof.json.")
    parser.add_argument("--base", type=Path, help="Use this local tokenizer snapshot during baking.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Check the launch plan without preparing or training.")
    mode.add_argument("--prepare-only", action="store_true", help="Download and bake inputs on CPU without training.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    work = args.work_dir.resolve()
    if work.is_relative_to(repo):
        parser.error("--work-dir must be outside the checkout.")
    for path in (RECIPE, WRAPPER):
        verify_sha256(repo / path, {INPUT_SHA256[path]})
    if not (repo / "scripts/training/sft.py").is_file():
        parser.error("The checkout is missing Halo's SFT entry point.")
    inputs = args.dataset_dir.resolve() if args.dataset_dir else work / "dataset"
    if inputs.is_dir() or args.dataset_dir:
        verify_dataset(inputs)
    baked = work / "baked"
    output = work / "sft"
    common = [sys.executable, str(WRAPPER), "--config", str(RECIPE), "--baked", str(baked)]
    bake_cmd = [*common, "bake", "--train-rows", str(inputs / "train.jsonl"), "--proof", str(inputs / "proof.json")]
    if args.base:
        bake_cmd.extend(("--base", str(args.base.resolve())))
    train_cmd = [*common, "train", "--output-dir", str(output), "--halo-root", str(repo)]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dataset": DATASET,
                    "dataset_checked": inputs.is_dir(),
                    "bake": bake_cmd,
                    "train": train_cmd,
                    "checkpoint": f"checkpoint-{EVAL_STEP}",
                }
            )
        )
        return
    work.mkdir(parents=True, exist_ok=True)
    if not inputs.is_dir():
        download_dataset(inputs)
    os.environ.update(
        {
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    if not baked.exists():
        subprocess.run(bake_cmd, cwd=repo, check=True)
    verify_bake(baked)
    if args.prepare_only:
        print(json.dumps({"baked": str(baked), **BAKE_COUNTS}))
        return
    subprocess.run(train_cmd, cwd=repo, check=True)
    print(json.dumps({"evaluation_adapter": str(verify_checkpoints(output))}))


if __name__ == "__main__":
    main()
