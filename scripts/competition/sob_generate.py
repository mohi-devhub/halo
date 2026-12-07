"""Generate final-text responses for the pinned SOB release with Inkling 2 Mini."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import redirect_stdout
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download
from sob.common.prompts import SYSTEM_PROMPT, build_user_message
from sob_full_metrics import PARQUET_NAMES, SOB_SEED, frozen_item_indices
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SOB_REVISION = "c118e38abdef6a8e1beba183405c70b28ff7d5a8"
SPLITS = {
    "text": ("data/test-00000-of-00001.parquet", "b86a475557aa65028a0d2c71aac780c8258a2a8cf15cd76e1300d9cc241c81a5"),
    "image": (
        "image/train-00000-of-00001.parquet",
        "170b0f1bc77895abd904a9e437fb9ace456ccad97073e87421ca38423e0292db",
    ),
    "audio": (
        "audio/train-00000-of-00001.parquet",
        "d068de08f9cec7cd038a97cb9d8604e6df0e8b8bf1ca1eb3d28a1390776cc7f8",
    ),
}
FINAL_OPENER = "<|message_model|><|content_text|>"
THINKING = "<|content_thinking|>"
EOS = "<|content_model_end_sampling|>"


def emit(event: str, **fields) -> None:
    print("GATE9A " + json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def verify_sha256(path: Path, digest: str) -> None:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"SOB input checksum mismatch for {path.name}.")


def load_official_rows(root: Path, limit_per_split: int | None = None):
    root.mkdir(parents=True, exist_ok=True)
    for modality, (file, digest) in SPLITS.items():
        destination = root / f"{modality}.parquet"
        canonical = root / PARQUET_NAMES[modality]
        if canonical.is_file():
            destination = canonical
        if not destination.is_file():
            pending = destination.with_suffix(".partial")
            urlretrieve(f"https://huggingface.co/datasets/interfaze-ai/sob/resolve/{SOB_REVISION}/{file}", pending)
            verify_sha256(pending, digest)
            pending.replace(destination)
        verify_sha256(destination, digest)
        rows = parquet.read_table(destination, columns=["record_id", "context", "question", "json_schema"]).to_pylist()
        positions = frozen_item_indices(len(rows), limit_per_split)
        yield modality, [(index, rows[index]) for index in positions]


def render_sob_prompt(tokenizer, row: dict) -> list[int]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(row)},
    ]
    return render_off_prompt(tokenizer, messages)


def render_off_prompt(tokenizer, messages: list[dict]) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
    )
    return tokenizer.encode(rendered + FINAL_OPENER, add_special_tokens=False)


def parse_off_completion(tokenizer, ids: list[int]) -> str:
    thinking, text, end, model, stop = tokenizer.convert_tokens_to_ids(
        [THINKING, "<|content_text|>", "<|end_message|>", "<|message_model|>", EOS]
    )
    if thinking in ids:
        raise RuntimeError("OFF decoding emitted a native thinking marker.")
    final = []
    in_final = True
    for token in ids:
        if token in (stop, tokenizer.eos_token_id):
            break
        if token == text:
            in_final = True
        elif token in (end, model):
            in_final = False
        elif in_final:
            final.append(token)
    return tokenizer.decode(final)


def load_engine(checkpoint: str, max_model_len: int):
    revision = MODEL_REVISION if checkpoint == MODEL_ID else None
    config_path = (
        Path(hf_hub_download(MODEL_ID, filename="config.json", revision=MODEL_REVISION, token=False))
        if revision
        else Path(checkpoint) / "config.json"
    )
    config = json.loads(config_path.read_text())
    if config["text_config"]["loop_config"]["num_passes"] != 3:
        raise ValueError("The checkpoint must retain Inkling 2 Mini's three passes.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, token=False)
    engine = LLM(
        model=checkpoint,
        revision=revision,
        tokenizer_revision=revision,
        max_model_len=max_model_len,
        max_num_batched_tokens=8192,
        max_num_seqs=64,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0},
        speculative_config={"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"},
        disable_log_stats=True,
    )
    return tokenizer, engine


def generate_off(
    tokenizer,
    engine,
    prompts: list[list[int]],
    *,
    n: int,
    temperature: float,
    seed: int,
    max_new_tokens: int = 2048,
):
    params = SamplingParams(
        n=n,
        temperature=temperature,
        seed=seed,
        max_tokens=max_new_tokens,
        skip_special_tokens=False,
        stop_token_ids=[tokenizer.convert_tokens_to_ids(EOS)],
    )
    start = time.monotonic()
    outputs = engine.generate([{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False)
    seconds = time.monotonic() - start
    if len(outputs) != len(prompts) or any(len(result.outputs) != n for result in outputs):
        raise RuntimeError("The engine returned incomplete SOB responses.")
    return outputs, seconds


def run_official(
    checkpoint: str,
    parquet_dir: Path,
    started: float,
    max_seconds: float,
    *,
    seed: int = SOB_SEED,
    limit_per_split: int | None = None,
    loaded=None,
):
    tokenizer, engine = loaded if loaded is not None else load_engine(checkpoint, 65_536)
    groups = {
        modality: [(position, row["record_id"], render_sob_prompt(tokenizer, row)) for position, row in rows]
        for modality, rows in load_official_rows(parquet_dir, limit_per_split)
    }
    if max(len(prompt) for rows in groups.values() for _, _, prompt in rows) + 2048 > 65_536:
        raise ValueError("An official SOB row exceeds the inference window.")
    emit("model_ready", elapsed_s=time.time() - started, seed=seed)
    generate_off(tokenizer, engine, [item[2] for item in groups["text"][:2]], n=1, temperature=0, seed=seed)
    consumed = dict.fromkeys(groups, 0)
    elapsed = dict.fromkeys(groups, 0.0)

    def score_batch(modality, batch):
        outputs, seconds = generate_off(
            tokenizer, engine, [item[2] for item in batch], n=1, temperature=0, seed=seed
        )
        for (position, record, prompt), result in zip(batch, outputs, strict=True):
            output = result.outputs[0]
            emit(
                "row",
                modality=modality,
                mode="off",
                index=position,
                record_id=record,
                response=parse_off_completion(tokenizer, output.token_ids),
                thinking_tokens=0,
                output_tokens=len(output.token_ids),
                prompt_tokens=len(prompt),
                finish_reason=output.finish_reason,
                thinking_marker=False,
            )
        emit("batch", modality=modality, mode="off", n=len(batch), seconds=seconds)
        consumed[modality] += len(batch)
        elapsed[modality] += seconds

    def budget_check():
        duration = time.time() - started
        projection = duration + 1.08 * sum(
            elapsed[modality] / consumed[modality] * (len(rows) - consumed[modality])
            for modality, rows in groups.items()
        )
        emit("budget", elapsed_s=duration, projected_s=projection)
        if projection > max_seconds:
            raise RuntimeError("Projected evaluation duration exceeds the budgeted time.")

    for modality, pilot_count in zip(groups, (64, 48, 16), strict=True):
        score_batch(modality, groups[modality][:pilot_count])
    budget_check()
    for modality, rows in groups.items():
        batch_size = 16 if modality == "audio" else 64
        while consumed[modality] < len(rows):
            offset = consumed[modality]
            score_batch(modality, rows[offset : offset + batch_size])
            budget_check()
    emit("complete", elapsed_s=time.time() - started)
    return tokenizer, engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MODEL_ID)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--started-at", type=float, default=time.time())
    parser.add_argument("--seeds", type=int, nargs="+", default=[SOB_SEED])
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--log-dir", type=Path)
    args = parser.parse_args()
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    if len(set(args.seeds)) != len(args.seeds) or (len(args.seeds) > 1 and args.log_dir is None):
        parser.error("request distinct seeds and set --log-dir when running more than one seed")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    if args.log_dir is None:
        run_official(
            args.checkpoint,
            args.parquet_dir,
            args.started_at,
            args.max_seconds,
            seed=args.seeds[0],
            limit_per_split=args.limit_per_split,
        )
        return
    args.log_dir.mkdir(parents=True, exist_ok=False)
    loaded = load_engine(args.checkpoint, 65_536)
    for seed in args.seeds:
        with (args.log_dir / f"{seed}.log").open("x") as handle, redirect_stdout(handle):
            run_official(
                args.checkpoint,
                args.parquet_dir,
                time.time(),
                args.max_seconds,
                seed=seed,
                limit_per_split=args.limit_per_split,
                loaded=loaded,
            )
        print(f"Generated SOB responses for seed {seed}.", flush=True)


if __name__ == "__main__":
    main()
