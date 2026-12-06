"""Collect and grade native mixed-mode Mini completions for Halo offline GRPO."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from itertools import batched, zip_longest
from pathlib import Path

from scripts.competition.sob_general_probe import END, EOS, INTEGER, MODEL, TEXT, THINK, is_correct

SAMPLES = 4
BATCH_SIZE = 16
SEED = 90_913
MODES = {"text": "none", "reasoning": "high", "general": "low"}
SCHEMA_DELIMITER = "\n\nRespond with JSON matching this schema:\n"
WORD = re.compile(r"[^\W_]+")
NATIVE = re.compile(
    rf"(?:{re.escape(MODEL + THINK)}(?P<thought>.+?){re.escape(END)})?"
    rf"{re.escape(MODEL + TEXT)}(?P<answer>.+?){re.escape(END)}",
    re.DOTALL,
)


def load_groups(training_rows: Path, proof: Path) -> dict[str, list[dict]]:
    """Require every training row to belong to the audited mix and its recorded mode."""
    evidence = json.loads(proof.read_text())
    for split in ("official_eval", "development", "general_eval", "math_dev"):
        if evidence[f"{split}_overlap"] != 0:
            raise ValueError(f"Rollout input overlaps {split}.")
    raw = training_rows.read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence["train_sha256"]:
        raise ValueError("Rollout input must match the audited mixed training set.")
    groups, seen = {modality: [] for modality in MODES}, set()
    for line in raw.splitlines():
        row = json.loads(line)
        modality, record_id = row["modality"], row["record_id"]
        if modality not in MODES or row["reasoning_effort"] != MODES[modality] or record_id in seen:
            raise ValueError("Every rollout item needs its frozen mode and a unique revision ID.")
        seen.add(record_id)
        *prompt, reference = json.loads(row["messages"])
        roles = ["system", "user"] if modality == "text" else ["user"]
        if [message["role"] for message in prompt] != roles or reference["role"] != "assistant":
            raise ValueError("Rollout input has an incompatible native message structure.")
        group = {
            "record_id": record_id,
            "prompt": prompt,
            "reasoning_effort": row["reasoning_effort"],
            "modality": modality,
        }
        if modality == "text":
            _, marker, schema = prompt[-1]["content"].rpartition(SCHEMA_DELIMITER)
            if (
                not marker
                or row["source_split"] not in ("data-train", "data-validation")
                or reference.get("reasoning_content")
            ):
                raise ValueError("SOB rollout must use a frozen thinking-OFF JSON example.")
            group.update(json_schema=json.loads(schema), ground_truth=json.loads(reference["content"]))
        elif modality == "reasoning":
            match = INTEGER.fullmatch(reference["content"].strip())
            if (
                not match
                or not reference.get("reasoning_content", "").strip()
                or row["source_split"] != "gate9c-stock-distilled"
            ):
                raise ValueError("Reasoning rollout must have a verified high-effort integer target.")
            group["ground_truth"] = int(match[1])
        else:
            if row["source_split"] != "oasst-ready" or reference.get("reasoning_content"):
                raise ValueError("General rollout must use unchanged low-effort general replay.")
            group["ground_truth"] = reference["content"]
        groups[modality].append(group)
    counts = {modality: len(rows) for modality, rows in groups.items()}
    if (
        counts
        != {
            "text": evidence["sob_selected_training_rows"],
            "reasoning": evidence["teacher_selected_training_rows"],
            "general": evidence["general_selected_training_rows"],
        }
        or sum(counts.values()) != evidence["training_rows"]
    ):
        raise ValueError("Rollout membership and audited mix counts differ.")
    return groups


def _bare_words(text: str) -> Counter:
    return Counter(WORD.findall(unicodedata.normalize("NFKC", text).casefold()))


def grade(group: dict, assistant: dict, tokens: int, sob_reward) -> float:
    """Score correctness and format in the native output mode without changing the target."""
    answer = assistant["content"].strip()
    modality = group["modality"]
    if modality == "text":
        return sob_reward(group, answer, tokens)
    if modality == "reasoning":
        return float(is_correct("math", answer, group["ground_truth"])) + float(
            bool(assistant.get("reasoning_content"))
        )
    result, gold = _bare_words(answer), _bare_words(group["ground_truth"])
    support = result.total() + gold.total()
    return 2 * (result & gold).total() / support if support else 0.0


def _prompt_ids(tokenizer, group: dict) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        group["prompt"], tokenize=False, add_generation_prompt=True, reasoning_effort=group["reasoning_effort"]
    )
    if group["modality"] == "text":
        rendered += MODEL + TEXT
    return tokenizer.encode(rendered, add_special_tokens=False)


def parse_rollout(tokenizer, group: dict, prefix: list[int], candidate) -> tuple[dict | None, str | None]:
    """Keep only sampled token IDs representable by the unmodified Halo native template."""
    if candidate.finish_reason != "stop":
        return None, "incomplete"
    eos = tokenizer.convert_tokens_to_ids(EOS)
    ids = list(candidate.token_ids)
    if not ids or (ids[-1] != eos and candidate.stop_reason != eos):
        return None, "eos_unconfirmed"
    raw = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if group["modality"] == "text":
        raw = MODEL + TEXT + raw
    match = NATIVE.fullmatch(raw.removesuffix(EOS))
    if not match or not match["answer"].strip():
        return None, "native_blocks"
    thought = match["thought"]
    if "<|" in (match["answer"] + (thought or "")) or (thought is not None and not thought.strip()):
        return None, "native_blocks"
    assistant = {"role": "assistant", "content": match["answer"]}
    if thought is not None:
        assistant["reasoning_content"] = thought
    replay = tokenizer.apply_chat_template(
        [*group["prompt"], assistant], tokenize=False, reasoning_effort=group["reasoning_effort"]
    )
    sampled = ids if ids[-1] == eos else [*ids, eos]
    if tokenizer.encode(replay, add_special_tokens=False) != prefix + sampled:
        return None, "token_roundtrip"
    return assistant, None


def collect(
    engine,
    tokenizer,
    *,
    training_rows: Path,
    proof: Path,
    output: Path,
    max_seconds: float,
    generate_batch,
    sob_reward,
) -> dict:
    """Sample all four continuations per prompt and save groups with at least two faithful replays."""
    by_mode = load_groups(training_rows, proof)
    totals = {mode: len(rows) for mode, rows in by_mode.items()}
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Rollout collection requires a positive finite time budget.")
    pending = output.with_suffix(".incomplete")
    if output.exists() or pending.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    seen, stored, kept, varied, rejected, times = (Counter() for _ in range(6))
    with pending.open("x", encoding="utf-8") as handle:
        for turn in zip_longest(*(batched(rows, BATCH_SIZE) for rows in by_mode.values())):
            for batch in filter(None, turn):
                batch_start = time.monotonic()
                mode = batch[0]["modality"]
                prefixes = [_prompt_ids(tokenizer, group) for group in batch]
                results, _ = generate_batch(
                    tokenizer, engine, prefixes, n=SAMPLES, temperature=0.7, seed=SEED + seen.total()
                )
                for group, prefix, result in zip(batch, prefixes, results, strict=True):
                    if len(result.outputs) != SAMPLES:
                        raise RuntimeError("The engine returned fewer than four planned samples.")
                    completions, rewards = [], []
                    for candidate in result.outputs:
                        message, rejection = parse_rollout(tokenizer, group, prefix, candidate)
                        if message is None:
                            rejected[f"{mode}/{rejection}"] += 1
                            continue
                        reward = grade(group, message, len(candidate.token_ids), sob_reward)
                        if not math.isfinite(reward) or not 0 <= reward <= 2:
                            raise ValueError("Rollout reward must be finite and in [0, 2].")
                        completions.append([message])
                        rewards.append(reward)
                    kept[mode] += len(completions)
                    if len(completions) >= 2:
                        stored[mode] += 1
                        varied[mode] += len(set(rewards)) >= 2
                        row = {
                            "record_id": group["record_id"],
                            "modality": mode,
                            "prompt": group["prompt"],
                            "completions": completions,
                            "rewards": rewards,
                            "reasoning_effort": group["reasoning_effort"],
                        }
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                seen[mode] += len(batch)
                times[mode] += time.monotonic() - batch_start
                elapsed = time.monotonic() - started
                projected = elapsed + 1.15 * sum(
                    times[mode] / seen[mode] * (totals[mode] - seen[mode]) for mode in seen
                )
                sys.stdout.write(
                    f"GATE9C_GRPO_PROGRESS {seen.total()}/{sum(totals.values())} "
                    f"stored={stored.total()} varied={varied.total()} projected={projected:.1f}s\n"
                )
                sys.stdout.flush()
                mature = all(seen[mode] >= min(totals[mode], 4 * BATCH_SIZE) for mode in MODES)
                if elapsed > max_seconds or (mature and projected > max_seconds):
                    raise RuntimeError("Projected mixed offline rollouts exceed their time budget.")
    if seen != totals or any(varied[mode] == 0 for mode in MODES):
        raise RuntimeError("Mixed GRPO needs every planned prompt sampled and varied rewards in every mode.")
    pending.replace(output)
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    summary = {
        "prompt_counts": totals,
        "generated_counts": {mode: SAMPLES * count for mode, count in seen.items()},
        "native_replays": dict(kept),
        "unrepresentable_samples": dict(rejected),
        "groups_below_two_native_replays": {mode: seen[mode] - stored[mode] for mode in MODES},
        "stored_groups": dict(stored),
        "varied_groups": dict(varied),
        "rollout_output_sha256": digest,
        "elapsed_seconds": time.monotonic() - started,
    }
    sys.stdout.write("GATE9C_GRPO_COLLECTION " + json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")
    sys.stdout.flush()
    return summary
