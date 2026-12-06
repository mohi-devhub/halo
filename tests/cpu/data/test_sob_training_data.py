"""Test the source exclusions and targets of the SOB dataset builder."""

import json
import random

import pytest

from scripts.competition.sob_training_data import ContextOverlap, SplitGuard, sob_messages


def test_sob_cleanup_excludes_provenance_hash_and_near_duplicate_matches():
    context = " ".join(f"w{index}" for index in range(80))
    row = {"record_id": "eval", "source_id": "source", "context": context, "question": "Which value was recorded?"}
    guard = SplitGuard.from_rows([row])

    rewritten = {**row, "question": "Who answered?", "context": "Entirely separate notes."}
    assert guard.overlap(rewritten) == "record_id"
    assert guard.overlap({**rewritten, "record_id": "new"}) == "source_id"
    different_origin = {**rewritten, "record_id": "new", "source_id": "new"}
    assert guard.overlap({**different_origin, "context": context.upper().replace(" ", ", ")}) == "context_hash"
    assert (
        guard.overlap({**different_origin, "context": "Appendix. " + context.replace("w30", "edited")})
        == "near_context"
    )
    assert guard.overlap({**different_origin, "question": row["question"].upper()}) == "question_hash"
    assert guard.overlap(different_origin) is None


def test_sob_prefix_index_finds_every_containment_match_in_both_directions():
    rng = random.Random(613)
    references = [[f"ref{index}word{i}" for i in range(rng.randrange(18, 75))] for index in range(40)]
    sample = [
        [*ref[1:], *(f"extension{i}" for i in range(36))] if index % 2 else ref[2:-2]
        for index, ref in enumerate(references)
    ]
    sample += [[f"distractor{index}word{i}" for i in range(40)] for index in range(40)]
    overlap = ContextOverlap([" ".join(words) for words in references])

    def five_grams(words):
        return {tuple(words[index : index + 5]) for index in range(len(words) - 4)}

    reference_sets = [five_grams(words) for words in references]
    expected = []
    for words in sample:
        shingles = five_grams(words)
        expected.append(any(10 * len(shingles & ref) >= 9 * min(len(shingles), len(ref)) for ref in reference_sets))
    assert expected.count(True) == 40
    assert [overlap.matches(" ".join(words)) for words in sample] == expected


def test_sob_assistant_target_is_the_scorer_gold_object():
    row = {
        "context": "Lot 19 had six units.",
        "question": "Return the lot and quantity.",
        "json_schema": '{"type":"object","properties":{"lot":{"type":"string"},"count":{"type":"integer"}}}',
        "ground_truth": '{"lot":"19","count":6}',
        "validated_output": '{"lot":19,"count":6}',
    }
    system, user, assistant = sob_messages(row)
    assert system["role"] == "system"
    assert "Lot 19 had six units." in user["content"]
    assert "Return the lot and quantity." in user["content"]
    assert assistant == {"role": "assistant", "content": '{"count":6,"lot":"19"}'}
    assert json.loads(assistant["content"]) == json.loads(row["ground_truth"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
