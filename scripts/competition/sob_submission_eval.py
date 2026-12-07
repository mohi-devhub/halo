"""Evaluate stock Mini and the submitted adapter against the pinned SOB release."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
from urllib.request import urlretrieve

import numpy as np
from huggingface_hub import snapshot_download
from sob_full_metrics import (
    DATASET_REVISION,
    EVENT_PREFIXES,
    PARQUET_HASHES,
    PARQUET_NAMES,
    SOB_REVISION,
    SOB_SEED,
    frozen_item_indices,
    load_module,
    load_official_rows,
    score_candidate,
)

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
BASE_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
ADAPTER = "achu-mohith/inkling-mini-sob-checkpoint-74"
ADAPTER_FILES = {
    "adapter_config.json": "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0",
    "adapter_model.safetensors": "103c4e81da436f98c89e7c55e27b4dd1ea10d27fd5d2a6839813f0797312fe8f",
}
SEEDS = (SOB_SEED, SOB_SEED + 1, SOB_SEED + 2)
BOOTSTRAP_SEED = 902029
SPLIT_PATHS = {
    "text": "data/test-00000-of-00001.parquet",
    "image": "image/train-00000-of-00001.parquet",
    "audio": "audio/train-00000-of-00001.parquet",
}
SOB_LEADERBOARD_PATH = Path("scripts", "build_leaderboard.py")
SCORER_FILES = {
    Path("evaluate.py"): "e38e727490c5409dc4d457fa6f6bd3097209cdf5689851fcd33a6fbbd8fd382d",
    Path("sob", "common", "prompts.py"): "ad712a9213ae09f4786eb06342cdad478929b83f8a4b628462b926bc1b453bb4",
    Path("sob", "common", "serialization.py"): "4dbbd8c832a4f54f3f2bd47ed082ec0e7b3fc3991cc9c9e5e10fd1229e11a53b",
    Path("utils", "utils.py"): "3a2d271c7a9d57e7c8a9feeb73c1e5199e7ae395ff3ecb25349fe803f6994ac1",
    SOB_LEADERBOARD_PATH: "26aa5a1ea05f55b5cc94343196cc0918ce3ac932c3104d4cb30583465e243e51",
}
HERE = Path(__file__).resolve().parent


def verify_file(path: Path, sha256: str) -> None:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != sha256:
            raise ValueError(f"The checksum of {path.name} does not match its pinned release.")


def download_file(url: str, output: Path, sha256: str) -> None:
    if not output.is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        pending = output.with_suffix(".partial")
        try:
            urlretrieve(url, pending)
            verify_file(pending, sha256)
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)
    verify_file(output, sha256)


def load_assets(root: Path):
    scorer = root / "scorer"
    splits = root / "splits"
    for name, sha256 in SCORER_FILES.items():
        url = f"https://raw.githubusercontent.com/InterfazeAI/sob/{SOB_REVISION}/{name.as_posix()}"
        download_file(url, scorer / name, sha256)
    for split, path in SPLIT_PATHS.items():
        url = f"https://huggingface.co/datasets/interfaze-ai/sob/resolve/{DATASET_REVISION}/{path}"
        download_file(url, splits / PARQUET_NAMES[split], PARQUET_HASHES[split])
    sys.path.insert(0, str(scorer))
    try:
        evaluator = load_module(scorer / "evaluate.py", "_sob_evaluator")
        board = load_module(scorer / SOB_LEADERBOARD_PATH, "_sob_leaderboard")
        serializer = load_module(scorer / "sob/common/serialization.py", "_sob_serializer")
        extraction = load_module(scorer / "utils/utils.py", "_sob_extraction")
    finally:
        sys.path.pop(0)
    return scorer, splits, evaluator, board, serializer, extraction


def crop_log(source: Path, destination: Path, subset: dict[str, list[int]], *, replay: bool) -> None:
    physical_to_dense = {
        modality: {physical: dense for dense, physical in enumerate(positions)}
        for modality, positions in subset.items()
    }
    with source.open() as events, destination.open("x") as output:
        for line in events:
            prefix = next((value for value in EVENT_PREFIXES if line.startswith(value)), None)
            if prefix is None:
                continue
            row = json.loads(line.removeprefix(prefix))
            if row["event"] == "batch" and not replay:
                output.write(line)
            if row["event"] != "row":
                continue
            positions = physical_to_dense[row["modality"]]
            if row["index"] not in positions:
                if not replay:
                    raise ValueError("Live generation returned a row outside the selected sample.")
                continue
            row["index"] = positions[row["index"]]
            output.write(f"{prefix}{json.dumps(row, allow_nan=False)}\n")


def generate(args, root: Path, scorer: Path, splits: Path) -> None:
    adapter = Path(args.adapter)
    if not adapter.is_dir():
        adapter = Path(
            snapshot_download(
                args.adapter,
                allow_patterns=list(ADAPTER_FILES),
                token=False,
            )
        )
    for name, sha256 in ADAPTER_FILES.items():
        verify_file(adapter / name, sha256)
    base = args.base_dir or Path(snapshot_download(BASE_MODEL, revision=BASE_REVISION, token=False))
    verify_file(base / "config.json", BASE_CONFIG_SHA256)
    adapted = root / "checkpoint-74-folded"
    subprocess.run(
        [sys.executable, str(HERE / "sob_training_export.py"), "--base", base, "--adapter", adapter, "--output", adapted],
        check=True,
    )
    for label, checkpoint in (("stock", base), ("adapter", adapted)):
        command = [
            "env",
            f"PYTHONPATH={scorer}",
            sys.executable,
            str(HERE / "sob_generate.py"),
            "--checkpoint",
            str(checkpoint),
            "--parquet-dir",
            str(splits),
            "--log-dir",
            str(root / label),
            "--max-seconds",
            "1800",
            "--seeds",
            *map(str, SEEDS),
        ]
        if args.limit_per_split is not None:
            command.extend(("--limit-per-split", str(args.limit_per_split)))
        subprocess.run(command, check=True)


def run(args, root: Path, result: dict) -> None:
    scorer, splits, evaluator, board, serializer, extraction = load_assets(root)
    official = load_official_rows(splits, dict(zip(board.MODALITIES, (board.N_T, board.N_I, board.N_A), strict=True)))
    result["splits"] = {modality: len(rows) for modality, rows in official.items()}
    subset = None
    if args.limit_per_split is not None:
        subset = {modality: frozen_item_indices(len(rows), args.limit_per_split) for modality, rows in official.items()}
        official = {modality: [official[modality][i] for i in positions] for modality, positions in subset.items()}
        result["splits"] = {modality: len(rows) for modality, rows in official.items()}
    if not args.replay_stock:
        generate(args, root, scorer, splits)
    for label, replay in (("stock", args.replay_stock), ("adapter", args.replay_adapter)):
        runs = result["models"][label] = []
        for seed in SEEDS:
            raw = replay or root / label / f"{seed}.log"
            generation = raw
            if subset is not None:
                generation = root / f"{label}-{seed}-sample.log"
                crop_log(raw, generation, subset, replay=replay is not None)
            scoring = SimpleNamespace(
                generation_log=generation,
                responses_dir=None,
                model_id=label,
                seed=BOOTSTRAP_SEED - 1,
                bootstrap_samples=args.bootstrap_samples,
                paired_vs_leader=False,
            )
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            modalities, composite, _ = score_candidate(
                scoring, official, evaluator, board, serializer, extraction, rng
            )
            runs.append({
                "requested_seed": seed,
                "generation_seed": None if replay else seed,
                "modalities": modalities,
                "composite": composite,
            })
            key = "Diagnostic sample composite" if subset is not None else "Official SOB Overall"
            score = composite["overall_adj"]
            print(
                f"{label} seed {seed} ({result['execution']}) {key} {score['mean']:.4%} "
                f"[95% CI {score['ci95_low']:.4%}–{score['ci95_high']:.4%}].",
                flush=True,
            )
    if not args.replay_stock:
        shutil.rmtree(root / "checkpoint-74-folded")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=ADAPTER, help="Public adapter repository or staged adapter directory")
    parser.add_argument("--base-dir", type=Path, help="Existing snapshot of the pinned public base model")
    parser.add_argument("--work-dir", type=Path, help="Output directory outside the checkout")
    parser.add_argument("--dry-run", action="store_true", help="Check local entry points and print the plan")
    parser.add_argument("--limit-per-split", type=int, help="Deterministic smoke sample for each split")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--replay-stock", type=Path, help="Score a cached stock log without inference")
    parser.add_argument("--replay-adapter", type=Path, help="Score a cached adapter log without inference")
    args = parser.parse_args()
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")
    if bool(args.replay_stock) != bool(args.replay_adapter) or (args.replay_stock and args.limit_per_split is None):
        parser.error("CPU replay requires both logs and an explicit --limit-per-split")
    result = {
        "execution": "recorded replay" if args.replay_stock else "live inference",
        "scope": "diagnostic smoke" if args.limit_per_split is not None else "official benchmark",
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "adapter": args.adapter,
        "adapter_files_sha256": ADAPTER_FILES,
        "dataset_revision": DATASET_REVISION,
        "scorer_revision": SOB_REVISION,
        "seeds": SEEDS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "models": {},
    }
    if args.dry_run:
        for name in ("sob_training_export.py", "sob_generate.py", "sob_full_metrics.py"):
            (HERE / name).read_bytes()
        result["entry_points"] = ["sob_training_export.py", "sob_generate.py", "sob_full_metrics.py"]
        print(json.dumps({"dry_run": True, **result}, indent=2))
        return
    root = (args.work_dir or Path(mkdtemp(prefix="halo-sob-eval-"))).resolve()
    if root.is_relative_to(HERE.parent.parent):
        parser.error("--work-dir must be outside the checkout")
    root.mkdir(parents=True, exist_ok=True)
    output = root / "results.json"
    if output.exists():
        raise FileExistsError(output)
    run(args, root, result)
    with output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"SOB results written to {output}.")


if __name__ == "__main__":
    main()
