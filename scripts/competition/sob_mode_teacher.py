"""Collect native high-effort responses from the pinned stock Mini checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from itertools import batched
from pathlib import Path

from sob_general_probe import EOS, GENERAL_CAP, is_correct, read_native_response
from sob_generate import MODEL_ID, MODEL_REVISION, load_engine
from vllm import SamplingParams


def collect_teacher(engine, tokenizer, prompt_file: Path, proof_file: Path, output: Path) -> dict:
    evidence = json.loads(proof_file.read_text())
    raw = prompt_file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence["teacher_prompts_sha256"]:
        raise ValueError("Teacher prompts must match the frozen prompt proof.")
    rows = json.loads(raw)
    if sorted(row["index"] for row in rows) != list(range(len(rows))):
        raise ValueError("Teacher prompts must have one row per frozen index.")
    prompts = tokenizer.apply_chat_template(
        [[{"role": "user", "content": row["prompt"]}] for row in rows],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="high",
    )
    prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    params = SamplingParams(
        temperature=0,
        max_tokens=GENERAL_CAP,
        skip_special_tokens=False,
        stop_token_ids=[tokenizer.convert_tokens_to_ids(EOS)],
    )
    pending = output.with_suffix(".incomplete")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    capped = correct_with_thinking = 0
    with pending.open("x") as handle:
        for batch in batched(zip(rows, prompt_ids, strict=True), 64):
            completions = engine.generate([{"prompt_token_ids": ids} for _, ids in batch], params, use_tqdm=False)
            for (row, _), request in zip(batch, completions, strict=True):
                (candidate,) = request.outputs
                ids = list(candidate.token_ids)
                capped += candidate.finish_reason == "length"
                decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                answer, thinking = read_native_response(decoded)
                correct_with_thinking += (
                    candidate.finish_reason == "stop" and thinking and is_correct(row["kind"], answer, row["gold"])
                )
                captured = {
                    "index": row["index"],
                    "raw": decoded,
                    "output_token_ids": ids,
                    "finish_reason": candidate.finish_reason,
                    "stop_reason": candidate.stop_reason,
                }
                handle.write(json.dumps(captured, ensure_ascii=False, allow_nan=False) + "\n")
            print(
                f"GATE9C_TEACHER_PROGRESS {batch[-1][0]['index'] + 1} {len(rows)} {correct_with_thinking}", flush=True
            )
    pending.replace(output)
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    metrics = {
        "teacher": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "rows": len(rows),
        "correct_with_thinking": correct_with_thinking,
        "length_capped": capped,
        "seconds": time.monotonic() - started,
        "teacher_output_sha256": digest,
    }
    print("GATE9C_TEACHER " + json.dumps(metrics, allow_nan=False), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-checkpoint", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.stock_checkpoint.name != MODEL_REVISION:
        raise ValueError("Distillation requires the pinned stock Mini snapshot.")
    tokenizer, engine = load_engine(str(args.stock_checkpoint), 8192)
    collect_teacher(engine, tokenizer, args.prompts, args.proof, args.output)


if __name__ == "__main__":
    main()
