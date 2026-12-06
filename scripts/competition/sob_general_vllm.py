"""Run frozen high-thinking general probes on an already loaded Mini vLLM engine."""

from __future__ import annotations

import json
import time
from itertools import batched
from pathlib import Path

from sob_general_probe import (
    END,
    EOS,
    FROZEN_SHA256,
    GENERAL_CAP,
    MODEL,
    TEXT,
    THINK,
    is_correct,
    load_general_probe,
    read_native_response,
)
from vllm import SamplingParams


def count_thinking_tokens(token_ids: list[int], tokenizer) -> int:
    thinking, count = False, 0
    thought, *boundary = tokenizer.convert_tokens_to_ids([THINK, END, EOS, TEXT, MODEL])
    for token in token_ids:
        if token == thought:
            thinking = True
        elif token in boundary:
            thinking = False
        elif thinking:
            count += 1
    return count


def run_general_rows(
    engine,
    tokenizer,
    workload: list[dict],
    *,
    model_label: str,
    batch_size: int = 64,
    emit_rows: bool = True,
) -> list[dict]:
    """Greedily score prepared prompts at native high effort."""
    params = SamplingParams(
        temperature=0,
        max_tokens=GENERAL_CAP,
        skip_special_tokens=False,
        stop_token_ids=[tokenizer.convert_tokens_to_ids(EOS)],
    )
    results = []
    for rows in batched(workload, batch_size):
        messages = [[{"role": "user", "content": row["prompt"]}] for row in rows]
        prompts = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="high",
        )
        prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        completions = engine.generate(
            [{"prompt_token_ids": ids} for ids in prompt_ids],
            params,
            use_tqdm=False,
        )
        for row, ids, completion in zip(rows, prompt_ids, completions, strict=True):
            candidate = completion.outputs[0]
            raw = tokenizer.decode(candidate.token_ids, skip_special_tokens=False)
            answer, thought = read_native_response(raw)
            thinking_tokens = count_thinking_tokens(candidate.token_ids, tokenizer)
            result = {
                "model": model_label,
                "kind": row["kind"],
                "index": row["index"],
                "correct": is_correct(row["kind"], answer, row["gold"]),
                "thinking": thought,
                "thinking_tokens": thinking_tokens,
                "prompt_tokens": len(ids),
                "completion_tokens": len(candidate.token_ids),
                "length_capped": candidate.finish_reason == "length",
            }
            results.append(result)
            if emit_rows:
                print("GATE9B_GENERAL " + json.dumps(result, allow_nan=False), flush=True)
    return results


def run_general_probe(
    engine,
    tokenizer,
    workload_path: Path,
    *,
    model_label: str,
    batch_size: int = 64,
    expected_sha256: str = FROZEN_SHA256,
    output: Path | None = None,
) -> list[dict]:
    """Greedily generate all frozen answers and emit row telemetry without raw prompts or answers."""
    started = time.monotonic()
    workload = load_general_probe(Path(workload_path), expected_sha256)
    results = run_general_rows(engine, tokenizer, workload, model_label=model_label, batch_size=batch_size)
    if output is not None:
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(
        "GATE9B_GENERAL_DONE "
        + json.dumps(
            {
                "model": model_label,
                "rows": len(results),
                "seconds": time.monotonic() - started,
            }
        ),
        flush=True,
    )
    return results
