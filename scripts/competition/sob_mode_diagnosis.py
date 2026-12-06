"""Diagnose native thinking on the original Gate 9b math responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from scripts.competition.sob_general_probe import FROZEN_SHA256, GENERAL_CAP, load_general_probe

LOG_PREFIX = b"GATE9B_GENERAL "
FAILURES = ("truncated", "no_thinking", "format", "wrong_after_thinking")


def load_math_telemetry(path: Path, model: str, expected: set[int]) -> tuple[list[dict], str]:
    """Require exactly one response for each frozen math index and hash the original log."""
    digest = hashlib.sha256()
    rows = {}
    with path.open("rb") as log:
        for line in log:
            digest.update(line)
            if not line.startswith(LOG_PREFIX):
                continue
            row = json.loads(line[len(LOG_PREFIX) :])
            if row["kind"] != "math":
                continue
            index = row["index"]
            if row["model"] != model or index not in expected or index in rows:
                raise ValueError(f"Unexpected or repeated math response for {model}, index {index}.")
            rows[index] = row
    if rows.keys() != expected:
        raise ValueError(f"Missing math responses for {model}, indices {sorted(expected - rows.keys())}.")
    return [rows[index] for index in sorted(rows)], digest.hexdigest()


def classify_math_response(row: dict) -> str:
    """Classify by correctness, then cap status, native thinking, and final answer format."""
    if row["correct"]:
        return "correct"
    if row["length_capped"]:
        return "truncated"
    if not row["thinking"]:
        return "no_thinking"
    format_valid = row.get("answer_format_valid")
    if not isinstance(format_valid, bool):
        raise ValueError("An uncapped wrong answer with native thinking needs final format telemetry.")
    return "wrong_after_thinking" if format_valid else "format"


def summarize_math(rows: list[dict]) -> dict:
    counts = Counter(classify_math_response(row) for row in rows)
    thinking = [row for row in rows if row["thinking"]]
    tokens = [row["thinking_tokens"] for row in rows]
    return {
        "items": len(rows),
        "correct": counts["correct"],
        "native_thinking": len(thinking),
        "native_thinking_fraction": len(thinking) / len(rows),
        "thinking_tokens": {"total": sum(tokens), "mean_per_item": mean(tokens), "median_per_item": median(tokens)},
        "correct_with_native_thinking": sum(row["correct"] for row in thinking),
        "correct_without_native_thinking": sum(row["correct"] for row in rows if not row["thinking"]),
        "length_capped": sum(row["length_capped"] for row in rows),
        "failures": {category: counts[category] for category in FAILURES},
    }


def build_diagnosis(workload: Path, stock: Path, sft: Path) -> dict:
    expected = {row["index"] for row in load_general_probe(workload) if row["kind"] == "math"}
    models = {}
    for name, checkpoint, path in (("stock", "stock", stock), ("sft", "checkpoint-232", sft)):
        rows, digest = load_math_telemetry(path, name, expected)
        models[name] = {"checkpoint": checkpoint, "log": path.name, "log_sha256": digest, **summarize_math(rows)}
    return {
        "source_gate": "9b",
        "fixture_sha256": FROZEN_SHA256,
        "reasoning_effort": "high",
        "completion_cap_tokens": GENERAL_CAP,
        "failure_precedence": ["correct", *FAILURES],
        "taxonomy_note": (
            "Each response has one category. Format and wrong-after-thinking refer to uncapped failures "
            "with native thinking. The original telemetry gave correctness, thinking and cap status. "
            "It cannot distinguish secondary formatting from arithmetic errors among no-thinking failures."
        ),
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--stock-log", type=Path, required=True)
    parser.add_argument("--sft-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_diagnosis(args.workload, args.stock_log, args.sft_log)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
