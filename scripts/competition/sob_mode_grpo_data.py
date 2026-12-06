"""Store mixed-mode GRPO groups with an explicit Arrow conversation schema."""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import Dataset, Features, List, Value


def save_typed_rollouts(source: Path, destination: Path, expected_sha256: str) -> int:
    """Write the same verified rollout groups with nullable thinking fields."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("The rollout file differs from its captured checksum.")
    if destination.exists():
        raise FileExistsError(destination)
    message = {"role": Value("string"), "content": Value("string")}
    features = Features(
        {
            "record_id": Value("string"),
            "modality": Value("string"),
            "prompt": List(message),
            "completions": List(List({**message, "reasoning_content": Value("string")})),
            "rewards": List(Value("float64")),
            "reasoning_effort": Value("string"),
        }
    )
    dataset = Dataset.from_list([json.loads(line) for line in raw.splitlines()], features=features)
    dataset.save_to_disk(str(destination))
    return len(dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(f"Stored {save_typed_rollouts(args.source, args.output, args.sha256)} typed rollout groups.", flush=True)


if __name__ == "__main__":
    main()
