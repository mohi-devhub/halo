"""Freeze the checkpoint with the highest score on the complete SOB development set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def freeze_selection(scores: Path, steps: list[int], proof: Path, output: Path) -> dict:
    if len(steps) < 2 or len(set(steps)) != len(steps):
        raise ValueError("List every distinct saved step for the checkpoint sweep.")
    evidence = json.loads(proof.read_text())
    digest = evidence["dev_sha256"]
    expected = evidence["dev_counts"]
    candidates = []
    for step in sorted(steps):
        label = f"checkpoint-{step}"
        row = json.loads((scores / f"{label}.json").read_text())
        if (
            row["label"] != label
            or row["dev_sha256"] != digest
            or {name: score["items"] for name, score in row["splits"].items()} != expected
        ):
            raise ValueError(f"Development scores for {label} do not cover the frozen dev set.")
        score = sum(group["leaf_value_em"] for group in row["splits"].values()) / len(expected)
        if not 0 <= score <= 1 or not math.isclose(score, row["macro_value_accuracy"]):
            raise ValueError(f"Invalid macro score for {label}.")
        candidates.append(row)
    selected = max(candidates, key=lambda row: row["macro_value_accuracy"])["label"]
    result = {"dev_sha256": digest, "checkpoints": candidates, "selected": selected}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = freeze_selection(args.scores, args.steps, args.proof, args.output)
    print("GATE9B_SELECTED " + result["selected"], flush=True)


if __name__ == "__main__":
    main()
