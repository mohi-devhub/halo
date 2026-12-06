"""Collect four scored Mini completions per audited SOB SFT item."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from itertools import batched
from pathlib import Path

from evaluate import evaluate_record
from sob.common.serialization import build_eval_record
from sob_generate import generate_off, load_engine, parse_off_completion, render_off_prompt
from utils.utils import extract_json

SCHEMA_DELIMITER = "\n\nRespond with JSON matching this schema:\n"
SAMPLES = 4
SEED = 90903
BATCH_SIZE = 16


def load_training_group(path: Path, proof: Path) -> list[dict]:
    evidence = json.loads(proof.read_text())
    for split in ("official_eval", "development", "general_eval"):
        if evidence[f"{split}_overlap"] != 0:
            raise ValueError(f"The training proof reports overlap with {split}.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence["train_sha256"]:
        raise ValueError("Rollout prompts must match the verified SFT training set.")
    groups = []
    for line in raw.splitlines():
        row = json.loads(line)
        if row["modality"] != "text":
            continue
        if row["source_split"] not in ("data-train", "data-validation") or row["reasoning_effort"] != "none":
            raise ValueError("Offline sampling accepts only the verified non-eval SOB training rows.")
        system, user, assistant = json.loads(row["messages"])
        if [system["role"], user["role"], assistant["role"]] != ["system", "user", "assistant"]:
            raise ValueError("Offline SOB rows require the native system, user and gold assistant turns.")
        _, separator, serialized_schema = user["content"].rpartition(SCHEMA_DELIMITER)
        if not separator:
            raise ValueError("The approved SOB prompt does not end with a JSON schema.")
        groups.append(
            {
                "record_id": row["record_id"],
                "prompt": [system, user],
                "json_schema": json.loads(serialized_schema),
                "ground_truth": json.loads(assistant["content"]),
            }
        )
    if len(groups) != evidence["sob_selected_training_rows"] or len({g["record_id"] for g in groups}) != len(groups):
        raise ValueError("Offline collection requires one group per audited SOB training item.")
    return groups


def reward_for_answer(group: dict, answer: str, output_tokens: int) -> float:
    candidate = extract_json(answer)
    serialized = build_eval_record(group, candidate, "selected-sft", "text", 0, output_tokens, 0.0)
    value = evaluate_record(serialized, "text").row["leaf_value_em"]
    try:
        native_json = json.loads(answer)
        json.dumps(native_json, allow_nan=False)
    except ValueError:
        native_json = None
    return value + float(isinstance(native_json, dict))


def collect(args: argparse.Namespace, *, tokenizer=None, engine=None) -> None:
    started = time.monotonic()
    groups = load_training_group(args.training_rows, args.proof)
    if engine is None:
        tokenizer, engine = load_engine(str(args.checkpoint), 8192)
    total = len(groups)
    seen = varying = 0
    measured_items = 0
    measured_seconds = 0.0
    pending = args.output.with_suffix(".incomplete")
    if args.output.exists() or pending.exists():
        raise FileExistsError(args.output)
    with pending.open("x") as handle:
        for batch in batched(groups, BATCH_SIZE):
            prompts = [render_off_prompt(tokenizer, group["prompt"]) for group in batch]
            outputs, batch_seconds = generate_off(
                tokenizer, engine, prompts, n=SAMPLES, temperature=0.7, seed=SEED + seen
            )
            if seen:
                measured_items += len(batch)
                measured_seconds += batch_seconds
            for group, result in zip(batch, outputs, strict=True):
                completions = []
                rewards = []
                for output in result.outputs:
                    answer = parse_off_completion(tokenizer, output.token_ids)
                    completions.append([{"role": "assistant", "content": answer}])
                    rewards.append(reward_for_answer(group, answer, len(output.token_ids)))
                if any(not math.isfinite(reward) or reward < 0 or reward > 2 for reward in rewards):
                    raise ValueError(f"Invalid SOB reward in {group['record_id']}.")
                varying += len(set(rewards)) > 1
                handle.write(
                    json.dumps(
                        {
                            "record_id": group["record_id"],
                            "prompt": group["prompt"],
                            "completions": completions,
                            "rewards": rewards,
                            "reasoning_effort": "none",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            seen += len(batch)
            duration = time.monotonic() - started
            projected = duration + 1.15 * (total - seen) * measured_seconds / max(measured_items, 1)
            print(f"GRPO collection {seen}/{total}, varied rewards {varying}, projected {projected:.1f}s", flush=True)
            if duration > args.max_seconds or (measured_items >= 5 * BATCH_SIZE and projected > args.max_seconds):
                raise RuntimeError("Projected offline completion collection exceeds the budgeted time.")
    if not varying:
        raise ValueError("All reward groups tie. Offline GRPO would train nothing.")
    pending.replace(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-rows", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
