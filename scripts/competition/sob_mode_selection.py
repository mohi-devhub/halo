"""Freeze an Inkling checkpoint that meets both Gate 9c dev floors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LEADERBOARD_CODE_SHA256 = "26aa5a1ea05f55b5cc94343196cc0918ce3ac932c3104d4cb30583465e243e51"
SOB_TOLERANCE = 0.005


def load_dev_score(scores: Path, label: str, proof: dict, math_proof: dict, *, required: tuple[str, ...]) -> dict:
    row = json.loads((scores / f"{label}.json").read_text())
    if row["label"] != label or any(part not in row for part in required):
        raise ValueError(f"Missing requested dev scores for {label}.")
    if "sob" in row:
        sob = row["sob"]
        if (
            row["dev_sha256"] != proof["dev_sha256"]
            or row["leaderboard_code_sha256"] != LEADERBOARD_CODE_SHA256
            or {name: split["items"] for name, split in sob["splits"].items()} != proof["dev_counts"]
            or sob["coverage"] != 1
            or not 0 <= sob["overall_adj"] <= 1
        ):
            raise ValueError(f"SOB scores for {label} must cover the complete frozen dev set.")
    if "math" in row:
        math = row["math"]
        if (
            row["math_dev_sha256"] != math_proof["math_dev_sha256"]
            or math["items"] != math_proof["math_dev_rows"]
            or type(math["correct"]) is not int
            or not 0 <= math["correct"] <= math["items"]
        ):
            raise ValueError(f"Math scores for {label} must cover the complete frozen dev set.")
    return row


def freeze_mode_selection(scores: Path, steps: list[int], proof: Path, math_proof: Path, output: Path) -> dict:
    if not steps or min(steps) <= 0 or len(set(steps)) != len(steps):
        raise ValueError("List every distinct saved checkpoint step.")
    sob_evidence = json.loads(proof.read_text())
    math_evidence = json.loads(math_proof.read_text())
    math_items = math_evidence["math_dev_rows"]
    if sob_evidence["development_overlap"] != 0 or type(math_items) is not int or math_items <= 0:
        raise ValueError("Use the frozen nonempty development sets and disjointness proof.")
    stock = load_dev_score(scores, "stock", sob_evidence, math_evidence, required=("math",))
    previous = load_dev_score(scores, "gate9b-nominee", sob_evidence, math_evidence, required=("sob",))
    sob_floor = previous["sob"]["overall_adj"] - SOB_TOLERANCE
    math_floor = (9 * stock["math"]["correct"] + 9) // 10
    candidates = []
    for step in sorted(steps):
        row = load_dev_score(scores, f"checkpoint-{step}", sob_evidence, math_evidence, required=("sob", "math"))
        sob_score = row["sob"]["overall_adj"]
        math_correct = row["math"]["correct"]
        row.update(
            step=step,
            sob_dev_pass=sob_score >= sob_floor,
            math_dev_pass=math_correct >= math_floor,
        )
        candidates.append(row)

    def standing(row):
        return row["sob"]["overall_adj"], row["math"]["correct"], -row["step"]

    def tradeoff(row):
        sob_gap = max(0.0, sob_floor - row["sob"]["overall_adj"])
        math_gap = max(0, math_floor - row["math"]["correct"]) / math_items
        return -max(sob_gap, math_gap), -(sob_gap + math_gap), *standing(row)

    eligible = [row for row in candidates if row["sob_dev_pass"] and row["math_dev_pass"]]
    result = {
        "dev_sha256": sob_evidence["dev_sha256"],
        "math_dev_sha256": math_evidence["math_dev_sha256"],
        "stock": stock,
        "gate9b_nominee": previous,
        "sob_floor": sob_floor,
        "math_floor_correct": math_floor,
        "math_items": math_items,
        "checkpoints": candidates,
        "selected": max(eligible, key=standing)["label"] if eligible else None,
        "diagnostic": None if eligible else max(candidates, key=tradeoff)["label"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--math-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = freeze_mode_selection(args.scores, args.steps, args.proof, args.math_proof, args.output)
    outcome = {key: result[key] for key in ("selected", "diagnostic", "sob_floor", "math_floor_correct")}
    print("GATE9C_DEV_SELECTION " + json.dumps(outcome, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
