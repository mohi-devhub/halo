"""Verify frozen split isolation and exact native teacher trace replay."""

import json

import pytest

from scripts.competition.sob_general_probe import END, EOS, MODEL, TEXT, THINK
from scripts.competition.sob_mode_data import _audit_prompt, _check_indices, _eligible_prompts, verified_trace
from scripts.competition.sob_mode_data_prompts import MATH_DEV_ROWS, TEACHER_CANDIDATES
from scripts.competition.sob_training_data import SplitGuard


class MarkerTokenizer:
    eos = 300_000

    def convert_tokens_to_ids(self, token):
        assert token == EOS
        return self.eos

    def encode(self, content, *, add_special_tokens):
        assert not add_special_tokens
        ids = [ord(character) for character in content.removesuffix(EOS)]
        return ids + [self.eos] if content.endswith(EOS) else ids

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(EOS if token == self.eos else chr(token) for token in ids)

    def apply_chat_template(self, messages, *, tokenize, reasoning_effort, add_generation_prompt=False):
        assert not tokenize and reasoning_effort == "high"
        prefix = messages[0]["content"] + END
        if add_generation_prompt:
            return prefix
        assistant = messages[1]
        return (
            prefix
            + MODEL
            + THINK
            + assistant["reasoning_content"]
            + END
            + MODEL
            + TEXT
            + assistant["content"]
            + END
            + EOS
        )


def _sample(tokenizer, raw, *, finish_reason="stop", stop_reason=None):
    return {
        "index": 0,
        "raw": raw,
        "output_token_ids": tokenizer.encode(raw, add_special_tokens=False),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
    }


def test_recorded_native_trace_and_verified_eos_omission_keep_exact_supervision():
    tokenizer = MarkerTokenizer()
    prompt = {
        "index": 0,
        "record_id": "example",
        "prompt": "Compute two times thirteen.",
        "family": "capacity",
        "gold": 26,
    }
    raw = MODEL + THINK + "  2 times 13 equals 26. " + END + MODEL + TEXT + "26" + END
    exact, failure = verified_trace(prompt, _sample(tokenizer, raw + EOS), tokenizer, 4096)
    omitted, omitted_failure = verified_trace(
        prompt, _sample(tokenizer, raw, stop_reason=tokenizer.eos), tokenizer, 4096
    )
    assert failure is None and omitted_failure is None
    assert exact == omitted
    assert json.loads(exact["messages"])[-1] == {
        "role": "assistant",
        "reasoning_content": "  2 times 13 equals 26. ",
        "content": "26",
    }
    assert exact["reasoning_effort"] == "high"


def test_trace_filter_rejects_wrong_truncated_and_non_native_samples():
    tokenizer = MarkerTokenizer()
    prompt = {
        "index": 0,
        "record_id": "example",
        "prompt": "Calculate two times thirteen.",
        "family": "capacity",
        "gold": 26,
    }
    thinking = MODEL + THINK + "Multiply two by thirteen." + END
    final = MODEL + TEXT + "26" + END + EOS
    cases = (
        (_sample(tokenizer, thinking + final, finish_reason="length"), "incomplete_generation"),
        (_sample(tokenizer, thinking + final.removesuffix(EOS)), "missing_sampling_eos"),
        (_sample(tokenizer, final), "bad_native_blocks"),
        (_sample(tokenizer, thinking + thinking + final), "bad_native_blocks"),
        (_sample(tokenizer, thinking + final.replace("26", "27")), "wrong_answer_or_format"),
        ({**_sample(tokenizer, thinking + final), "raw": final}, "decode_mismatch"),
    )
    for sample, expected in cases:
        assert verified_trace(prompt, sample, tokenizer, 4096) == (None, expected)


def test_teacher_and_dev_are_disjoint_and_process_refuses_reused_eval_prompts():
    dev, _ = _eligible_prompts({}, development=True, count=MATH_DEV_ROWS)
    dev_guard = SplitGuard.from_rows([_audit_prompt(row) for row in dev])
    teacher, _ = _eligible_prompts({"math_dev": dev_guard}, development=False, count=TEACHER_CANDIDATES)
    assert not ({row["family"] for row in dev} & {row["family"] for row in teacher})
    assert all(dev_guard.overlap(_audit_prompt(row)) is None for row in teacher)
    assert len({row["prompt"] for row in teacher}) == TEACHER_CANDIDATES
    first_teacher = _audit_prompt(teacher[0])
    eval_row = {**first_teacher, "record_id": None, "source_id": None}
    filtered, rejected = _eligible_prompts(
        {"final_eval": SplitGuard.from_rows([eval_row])}, development=False, count=1
    )
    assert rejected == {"final_eval/context_hash": 1}
    assert filtered[0]["record_id"] == teacher[1]["record_id"]
    assert filtered[0]["index"] == 0


@pytest.mark.parametrize("indices", [[0, 2], [0, 0], [False, 1]])
def test_replay_requires_one_telemetry_row_per_frozen_index(indices):
    with pytest.raises(ValueError, match="one row per frozen prompt index"):
        _check_indices([{"index": index} for index in indices], 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
