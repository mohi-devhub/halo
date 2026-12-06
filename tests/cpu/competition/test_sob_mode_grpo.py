"""Check reward separation and the audited mixed-mode rollout boundary."""

import hashlib
import json

import pytest

from scripts.competition.sob_mode_grpo import grade, load_groups


def test_mode_rewards_grade_the_same_answer_in_its_own_mode():
    def sob_reward(group, answer, tokens):
        assert group["modality"] == "text"
        assert answer == '{"total": 8}' and tokens == 7
        return 2.0

    assert grade({"modality": "text"}, {"content": '{"total": 8}'}, 7, sob_reward) == 2
    reasoning = {"modality": "reasoning", "ground_truth": 8}
    assert grade(reasoning, {"content": "8", "reasoning_content": "2 times 4"}, 2, sob_reward) == 2
    assert grade(reasoning, {"content": "9", "reasoning_content": "2 times 4"}, 2, sob_reward) == 1
    assert grade(reasoning, {"content": "8"}, 1, sob_reward) == 1
    general = {"modality": "general", "ground_truth": "Explain filter pressure"}
    assert grade(general, {"content": "explain PRESSURE"}, 3, sob_reward) == pytest.approx(0.8)


def test_rollout_refuses_unverified_mix_before_parsing_samples(tmp_path):
    training = tmp_path / "train.jsonl"
    proof = tmp_path / "proof.json"
    training.write_bytes(b'{"unverified": true}\n')
    metadata = {f"{name}_overlap": 0 for name in ("official_eval", "development", "general_eval", "math_dev")}
    metadata["math_dev_overlap"] = 1
    proof.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="overlaps math_dev"):
        load_groups(training, proof)
    metadata["math_dev_overlap"] = 0
    metadata["train_sha256"] = hashlib.sha256(b"different records").hexdigest()
    proof.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="audited mixed training set"):
        load_groups(training, proof)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
