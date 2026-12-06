"""Check that mixed optional thoughts retain their Arrow message structure."""

import hashlib
import json

import pytest
from datasets import List, Value, load_from_disk

from scripts.competition.sob_mode_grpo_data import save_typed_rollouts


def test_typed_native_groups_render_to_completion_strings(tmp_path):
    source = tmp_path / "rollouts.jsonl"
    target = tmp_path / "typed"
    row = {
        "record_id": "test-group",
        "modality": "reasoning",
        "prompt": [{"role": "user", "content": "What is 2 plus 3?"}],
        "completions": [
            [{"role": "assistant", "content": "5", "reasoning_content": "Add the two quantities."}],
            [{"role": "assistant", "content": "6"}],
        ],
        "rewards": [2.0, 0.0],
        "reasoning_effort": "high",
    }
    raw = (json.dumps(row) + "\n").encode()
    source.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    assert save_typed_rollouts(source, target, digest) == 1
    loaded = load_from_disk(str(target))
    assert loaded[0]["completions"][1][0]["reasoning_content"] is None
    assert loaded[0]["rewards"] == row["rewards"]

    rendered = loaded.map(lambda _: {"prompt": "question", "completions": ["reasoned 5", "6"]})
    assert rendered.features["completions"] == List(Value("string"))
    assert rendered[0]["completions"] == ["reasoned 5", "6"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
