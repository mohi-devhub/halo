"""Verify failure precedence and complete pairing of Gate 9b math telemetry."""

import hashlib
import json

import pytest

from scripts.competition.sob_mode_diagnosis import classify_math_response, load_math_telemetry, summarize_math


def test_failure_precedence_and_native_thought_counts():
    rows = [
        {"correct": True, "thinking": False, "length_capped": False, "thinking_tokens": 0},
        {"correct": False, "thinking": False, "length_capped": True, "thinking_tokens": 0},
        {"correct": False, "thinking": False, "length_capped": False, "thinking_tokens": 0},
        {
            "correct": False,
            "thinking": True,
            "length_capped": False,
            "thinking_tokens": 10,
            "answer_format_valid": False,
        },
        {
            "correct": False,
            "thinking": True,
            "length_capped": False,
            "thinking_tokens": 20,
            "answer_format_valid": True,
        },
    ]
    result = summarize_math(rows)
    assert result["failures"] == {"truncated": 1, "no_thinking": 1, "format": 1, "wrong_after_thinking": 1}
    assert result["correct_without_native_thinking"] == 1
    assert result["native_thinking_fraction"] == 0.4
    assert result["thinking_tokens"] == {"total": 30, "mean_per_item": 6, "median_per_item": 0}

    del rows[-1]["answer_format_valid"]
    with pytest.raises(ValueError, match="needs final format telemetry"):
        classify_math_response(rows[-1])


def test_requires_one_response_per_index_and_hashes_the_whole_log(tmp_path):
    path = tmp_path / "probe.log"
    response = {"model": "sft", "kind": "math", "index": 0}
    line = f"GATE9B_GENERAL {json.dumps(response)}\n".encode()
    raw = b"worker started\n" + line
    path.write_bytes(raw)
    assert load_math_telemetry(path, "sft", {0}) == ([response], hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="Missing math responses"):
        load_math_telemetry(path, "sft", {0, 1})

    path.write_bytes(raw + line)
    with pytest.raises(ValueError, match="repeated math response"):
        load_math_telemetry(path, "sft", {0})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
