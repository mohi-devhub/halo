"""Score the 300 MMLU and 50 arithmetic items for Gate 9b."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

CHOICE = re.compile(r"(?:Answer:\s*)?([A-D])\.?\s*", re.IGNORECASE)
INTEGER = re.compile(r"(?:Answer:\s*)?([+-]?[0-9]+)\.?\s*", re.IGNORECASE)
MODEL = "<|message_model|>"
TEXT = "<|content_text|>"
THINK = "<|content_thinking|>"
END = "<|end_message|>"
EOS = "<|content_model_end_sampling|>"
GENERAL_CAP = 2048
FROZEN_SHA256 = "e6efeb0f88a81648a20177f2eb01f19014c40f88db6f523d2d7f4980489178fb"


def load_general_probe(path: Path, expected_sha256: str = FROZEN_SHA256) -> list[dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("General probe bytes do not match the frozen MMLU and math fixture.")
    rows = json.loads(raw)
    expected = {(kind, index) for kind, count in (("mmlu", 300), ("math", 50)) for index in range(count)}
    ids = {(row["kind"], row["index"]) for row in rows}
    if ids != expected or len(rows) != len(expected):
        raise ValueError("The general probe requires exactly 300 MMLU and 50 math items.")
    return rows


def read_native_response(response: str, *, open_final: bool = False) -> tuple[str, bool]:
    """Read the model's final text and detect a nonempty native thought."""
    text = response.partition(TEXT)[-1] if TEXT in response else response if open_final else ""
    text = text.split("<|", maxsplit=1)[0].strip()
    has_thought = bool(response.partition(THINK)[2].partition(END)[0].strip())
    return text, has_thought


def is_correct(kind: str, answer: str, gold: int | str) -> bool:
    if kind == "mmlu":
        match = CHOICE.fullmatch(answer)
        return bool(match and match[1].upper() == gold)
    if kind == "math":
        match = INTEGER.fullmatch(answer)
        return bool(match and int(match[1]) == gold)
    raise ValueError(f"Unknown probe kind {kind!r}.")


def summarize_general(variants: dict[str, list[dict]], *, seed: int = 90902) -> dict:
    """Compute item-bootstrap intervals for each score and paired differences to stock."""
    rng = np.random.default_rng(seed)
    result = {}
    for kind, count in (("mmlu", 300), ("math", 50)):
        draw = rng.integers(0, count, size=(10_000, count))
        values = {}
        probes = {}
        for model, rows in variants.items():
            selected = sorted((row for row in rows if row["kind"] == kind), key=lambda row: row["index"])
            if [row["index"] for row in selected] != list(range(count)):
                raise ValueError(f"{model} does not have all {count} {kind} items.")
            values[model] = np.asarray([row["correct"] for row in selected], dtype=np.int8)
            low, high = np.quantile(values[model][draw].mean(axis=1), (0.025, 0.975))
            probes[model] = {
                "correct": int(values[model].sum()),
                "total": count,
                "accuracy": float(values[model].mean()),
                "ci95": [float(low), float(high)],
                "thinking": sum(row["thinking"] for row in selected),
                "length_capped": sum(row["length_capped"] for row in selected),
            }
        for model in values.keys() - {"stock"}:
            if "stock" in values:
                difference = values[model] - values["stock"]
                low, high = np.quantile(difference[draw].mean(axis=1), (0.025, 0.975))
                probes[model]["difference_from_stock"] = {
                    "accuracy": float(difference.mean()),
                    "ci95": [float(low), float(high)],
                }
        result[kind] = probes
    return result
