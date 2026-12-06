"""Select a Mini LoRA checkpoint on frozen fresh SOB dev rows and run paired general probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from evaluate import evaluate_record
from peft import PeftModel
from sob.common.prompts import SYSTEM_PROMPT, build_user_message
from sob.common.serialization import build_eval_record
from sob_general_freeze import build_workload
from sob_general_probe import (
    GENERAL_CAP,
    MODEL,
    TEXT,
    is_correct,
    load_general_probe,
    read_native_response,
    summarize_general,
)
from transformers import AutoModelForImageTextToText, AutoTokenizer
from utils.utils import extract_json

from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

MODALITIES = ("text", "image", "audio")
DEV_CAP = 768


def emit(kind: str, **fields) -> None:
    print("GATE9B_DEV " + json.dumps({"kind": kind, **fields}, allow_nan=False), flush=True)


def load_dev(path: Path, digest: str) -> list[dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Dev bytes must match the pre-training split proof.")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    counts = Counter(row["modality"] for row in rows)
    if counts != {"text": 500, "image": 64, "audio": 64}:
        raise ValueError("Dev requires 500 fresh text rows and separate OCR and transcript-style sets.")
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("Dev record IDs must be unique.")
    return rows


def load_base(base: Path):
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = "<|endoftext|>"
    model = AutoModelForImageTextToText.from_pretrained(
        base,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    if model.config.text_config.loop_num_passes != 3:
        raise ValueError("Expected three passes in the dev model.")
    finalize_loaded_model(model, str(base))
    return model, tokenizer


def render(tokenizer, messages: list[dict], *, thinking: bool) -> str:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="high" if thinking else "none",
    )
    return rendered if thinking else rendered + MODEL + TEXT


@torch.inference_mode()
def generate(model, tokenizer, prepared: list[tuple[dict, str]], *, batch_size: int, cap: int, thinking: bool):
    prepared = [(row, tokenizer.encode(prompt, add_special_tokens=False)) for row, prompt in prepared]
    prepared.sort(key=lambda item: len(item[1]))
    eos_id = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    for group in batched(prepared, batch_size):
        tokens = tokenizer.pad(
            {"input_ids": [ids for _, ids in group]},
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        width = tokens.input_ids.shape[1]
        generated = (
            model.generate(
                **tokens,
                do_sample=False,
                max_new_tokens=cap,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )[:, width:]
            .cpu()
            .tolist()
        )
        for (row, ids), suffix in zip(group, generated, strict=True):
            length_capped = eos_id not in suffix
            if not length_capped:
                suffix = suffix[: suffix.index(eos_id)]
            response = tokenizer.decode(suffix, skip_special_tokens=False)
            content, thought = read_native_response(response, open_final=not thinking)
            yield row, content, thought, length_capped, len(ids), len(suffix)


def score_dev(model, tokenizer, rows: list[dict], label: str, batch_size: int) -> dict:
    started = time.monotonic()
    totals = {modality: Counter() for modality in MODALITIES}
    prepared = [
        (
            row,
            render(
                tokenizer,
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_message(row)},
                ],
                thinking=False,
            ),
        )
        for row in rows
    ]
    for row, answer, thought, capped, prompt_length, output_length in generate(
        model,
        tokenizer,
        prepared,
        batch_size=batch_size,
        cap=DEV_CAP,
        thinking=False,
    ):
        modality = row["modality"]
        candidate = extract_json(answer)
        serialized = build_eval_record(row, candidate, label, modality, prompt_length, output_length, 0.0)
        official = evaluate_record(serialized, modality).row
        weight = official["difficulty_weight"]
        if not weight:
            raise ValueError(f"Dev row {row['record_id']} has no recognized schema complexity.")
        stats = totals[modality]
        stats["weight"] += weight
        stats["items"] += 1
        stats["thinking_rows"] += thought
        stats["length_capped"] += capped
        for metric in ("leaf_value_em", "schema_compliance", "strict_json_em"):
            stats[metric] += weight * official[metric]
    metrics = {
        modality: {
            **stats,
            **{
                metric: stats[metric] / stats["weight"]
                for metric in (
                    "leaf_value_em",
                    "schema_compliance",
                    "strict_json_em",
                )
            },
        }
        for modality, stats in totals.items()
    }
    result = {
        "label": label,
        "completion_cap": DEV_CAP,
        "macro_value_accuracy": sum(stats["leaf_value_em"] for stats in metrics.values()) / len(metrics),
        "splits": metrics,
        "seconds": time.monotonic() - started,
    }
    emit("dev", **result)
    return result


def score_general(model, tokenizer, workload: list[dict], label: str, batch_size: int) -> list[dict]:
    started = time.monotonic()
    prepared = [
        (row, render(tokenizer, [{"role": "user", "content": row["prompt"]}], thinking=True)) for row in workload
    ]
    results = [
        {
            "kind": row["kind"],
            "index": row["index"],
            "correct": is_correct(row["kind"], answer, row["gold"]),
            "thinking": thought,
            "length_capped": capped,
        }
        for row, answer, thought, capped, _, _ in generate(
            model,
            tokenizer,
            prepared,
            batch_size=batch_size,
            cap=GENERAL_CAP,
            thinking=True,
        )
    ]
    emit("general", label=label, seconds=time.monotonic() - started, metrics=summarize_general({label: results}))
    return results


def select(model, tokenizer, dev: list[dict], checkpoints: Path, output: Path, batch_size: int):
    sweep = []
    stock = score_dev(model, tokenizer, dev, "stock", batch_size)
    adapted = None
    for adapter in sorted(checkpoints.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1])):
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(adapter / "adapter_model.safetensors")
        if adapted is None:
            adapted = PeftModel.from_pretrained(model, adapter, adapter_name=adapter.name, token=False).eval()
        else:
            adapted.load_adapter(adapter, adapter_name=adapter.name, token=False)
            adapted.set_adapter(adapter.name)
        sweep.append(score_dev(adapted, tokenizer, dev, adapter.name, batch_size))
    if len(sweep) < 2:
        raise ValueError("Provide at least two complete SFT checkpoints for dev selection.")
    chosen = max(sweep, key=lambda result: result["macro_value_accuracy"])["label"]
    adapted.set_adapter(chosen)
    result = {"stock": stock, "checkpoints": sweep, "selected": chosen}
    (output / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    emit("selected", checkpoint=chosen)
    return adapted, chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--dev-sha256", required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--general-rows", type=Path, help="Frozen public probe JSON. Default fetches the pinned source."
    )
    parser.add_argument("--skip-general", action="store_true", help="Use when paired probes run in the vLLM eval job.")
    args = parser.parse_args()
    dev = load_dev(args.dev, args.dev_sha256)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load_base(args.base)
    adapted, chosen = select(model, tokenizer, dev, args.checkpoints, args.output_dir, args.batch_size)
    if not args.skip_general:
        workload = load_general_probe(args.general_rows) if args.general_rows else build_workload()
        with adapted.disable_adapter():
            base = score_general(adapted, tokenizer, workload, "stock", args.batch_size)
        result = score_general(adapted, tokenizer, workload, chosen, args.batch_size)
        payload = {
            "rows": {"stock": base, chosen: result},
            "scores": summarize_general({"stock": base, chosen: result}),
        }
        (args.output_dir / "general.json").write_text(json.dumps(payload, indent=2) + "\n")
        emit("paired_general", **payload["scores"])


if __name__ == "__main__":
    main()
