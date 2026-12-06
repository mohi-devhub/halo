"""Freeze the pinned MMLU questions and fixed arithmetic problems for Gate 9b."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from inkling_mini_quality import CHOICE_LABELS, load_quality_workload


def build_workload() -> list[dict]:
    workload = load_quality_workload(reduced=True)
    return [
        {"kind": kind, "index": index, "prompt": prompt, "gold": gold}
        for kind, items in (
            ("mmlu", [(prompt, CHOICE_LABELS[answer]) for prompt, answer in workload.multiple_choice]),
            ("math", workload.math),
        )
        for index, (prompt, gold) in enumerate(items)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contents = json.dumps(build_workload(), ensure_ascii=False, separators=(",", ":")) + "\n"
    args.output.write_text(contents)
    print(hashlib.sha256(contents.encode()).hexdigest())


if __name__ == "__main__":
    main()
