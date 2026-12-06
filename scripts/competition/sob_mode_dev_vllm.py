"""Score the frozen SOB and math development sets on a Mini vLLM engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from sob_dev_vllm import load_frozen_development, score_rows
from sob_full_metrics import load_module
from sob_general_probe import GENERAL_CAP
from sob_general_vllm import run_general_rows
from sob_generate import load_engine, verify_sha256
from sob_mode_selection import LEADERBOARD_CODE_SHA256


def score_frozen_sob(engine, tokenizer, dev: Path, proof: Path, leaderboard_code: Path, label: str) -> dict:
    rows, digest = load_frozen_development(dev, proof)
    verify_sha256(leaderboard_code, LEADERBOARD_CODE_SHA256)
    board = load_module(leaderboard_code, "_sob_mode_leaderboard")
    metrics = (*[name for name, _ in board.METRIC_KEYS], "strict_json_em")
    splits = score_rows(tokenizer, engine, rows, label, metrics)
    original = board.load_weighted_metrics
    try:
        board.load_weighted_metrics = lambda modality, _model: splits["splits"][modality]
        summary = board.compute_row(label)
    finally:
        board.load_weighted_metrics = original
    return {
        "dev_sha256": digest,
        "leaderboard_code_sha256": LEADERBOARD_CODE_SHA256,
        "sob": {**splits, **summary},
    }


def score_frozen_math(engine, tokenizer, dev: Path, proof: Path, label: str) -> dict:
    receipt = json.loads(proof.read_text())
    raw = dev.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != receipt["math_dev_sha256"]:
        raise ValueError("Math dev bytes must match the frozen disjointness proof.")
    rows = json.loads(raw)
    n = receipt["math_dev_rows"]
    if not n or [(row["kind"], row["index"]) for row in rows] != [("math", index) for index in range(n)]:
        raise ValueError("Math dev must contain every frozen arithmetic item in order.")
    if any(type(row["gold"]) is not int or not row["prompt"].strip() for row in rows):
        raise ValueError("Math dev requires nonempty prompts with integer gold answers.")
    started = time.monotonic()
    evaluated = run_general_rows(engine, tokenizer, rows, model_label=label, emit_rows=False)
    return {
        "math_dev_sha256": digest,
        "math": {
            "items": len(evaluated),
            "correct": sum(row["correct"] for row in evaluated),
            "thinking": sum(row["thinking"] for row in evaluated),
            "length_capped": sum(row["length_capped"] for row in evaluated),
            "mean_thinking_tokens": sum(row["thinking_tokens"] for row in evaluated) / n,
            "cap": GENERAL_CAP,
            "seconds": time.monotonic() - started,
        },
    }


def write_score(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("GATE9C_DEV_RESULT " + json.dumps(result, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--leaderboard-code", type=Path)
    parser.add_argument("--math-dev", type=Path)
    parser.add_argument("--math-proof", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--sob-only", action="store_true")
    reference.add_argument("--math-only", action="store_true")
    args = parser.parse_args()
    if not args.math_only and not all(
        path and path.is_file() for path in (args.dev, args.proof, args.leaderboard_code)
    ):
        parser.error("SOB dev requires existing --dev, --proof and --leaderboard-code files.")
    if not args.sob_only and not all(path and path.is_file() for path in (args.math_dev, args.math_proof)):
        parser.error("Math dev requires existing --math-dev and --math-proof files.")
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    tokenizer, engine = load_engine(args.checkpoint, 8192)
    result = {"label": args.label}
    if not args.math_only:
        result.update(score_frozen_sob(engine, tokenizer, args.dev, args.proof, args.leaderboard_code, args.label))
    if not args.sob_only:
        result.update(score_frozen_math(engine, tokenizer, args.math_dev, args.math_proof, args.label))
    result["wall_seconds"] = time.monotonic() - started
    write_score(args.output, result)


if __name__ == "__main__":
    main()
