"""Score a folded Mini checkpoint against the frozen, non-official SOB dev split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from itertools import batched
from pathlib import Path

from evaluate import evaluate_record
from sob.common.serialization import build_eval_record
from sob_generate import generate_off, load_engine, parse_off_completion, render_sob_prompt
from utils.utils import extract_json

DEV_COUNTS = {"text": 500, "image": 64, "audio": 64}
METRICS = ("leaf_value_em", "schema_compliance", "strict_json_em")
DEV_CAP = 768


def load_frozen_development(path: Path, proof: Path) -> tuple[list[dict], str]:
    receipt = json.loads(proof.read_text())
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != receipt["dev_sha256"] or receipt["development_overlap"] != 0:
        raise ValueError("Development data must match the disjointness proof.")
    rows = [json.loads(line) for line in raw.splitlines()]
    if Counter(row["modality"] for row in rows) != DEV_COUNTS:
        raise ValueError("Development set must contain all 628 frozen records.")
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("Development record IDs must be distinct.")
    return rows, digest


def score_rows(tokenizer, engine, rows: list[dict], label: str, metrics: tuple[str, ...] = METRICS) -> dict:
    prompts = [render_sob_prompt(tokenizer, row) for row in rows]
    if max(map(len, prompts)) + DEV_CAP > 8192:
        raise ValueError("A development prompt exceeds the inference window.")
    totals = {modality: Counter() for modality in DEV_COUNTS}
    seconds = 0.0
    for batch in batched(list(zip(rows, prompts, strict=True)), 64):
        outputs, duration = generate_off(
            tokenizer,
            engine,
            [prompt for _, prompt in batch],
            n=1,
            temperature=0,
            seed=902027,
            max_new_tokens=DEV_CAP,
        )
        seconds += duration
        for (row, prompt), result in zip(batch, outputs, strict=True):
            item = result.outputs[0]
            content = parse_off_completion(tokenizer, item.token_ids)
            modality = row["modality"]
            evaluated = evaluate_record(
                build_eval_record(
                    row,
                    extract_json(content),
                    label,
                    modality,
                    len(prompt),
                    len(item.token_ids),
                    duration / len(batch),
                ),
                modality,
            ).row
            weight = evaluated["difficulty_weight"]
            if weight <= 0:
                raise ValueError(f"Unknown schema weight for development row {row['record_id']}.")
            stats = totals[modality]
            stats["items"] += 1
            stats["weight"] += weight
            stats["length_capped"] += item.finish_reason == "length"
            for key in metrics:
                stats[key] += weight * evaluated[key]
    splits = {
        modality: {**value, **{key: value[key] / value["weight"] for key in metrics}}
        for modality, value in totals.items()
    }
    return {
        "label": label,
        "splits": splits,
        "macro_value_accuracy": sum(split["leaf_value_em"] for split in splits.values()) / len(splits),
        "cap": DEV_CAP,
        "seconds": seconds,
    }


def score_checkpoint(model: Path, rows: list[dict], label: str) -> dict:
    started = time.monotonic()
    tokenizer, engine = load_engine(str(model), 8192)
    return {**score_rows(tokenizer, engine, rows, label), "wall_seconds": time.monotonic() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, digest = load_frozen_development(args.dev, args.proof)
    result = score_checkpoint(args.checkpoint, rows, args.label)
    result["dev_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("GATE9B_DEV_RESULT " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
