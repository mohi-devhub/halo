"""Verify checkpoint selection accepts only the complete frozen dev sweep."""

import json

import pytest

from scripts.competition.sob_select_checkpoint import freeze_selection


def test_selects_dev_winner_and_favors_earliest_tie(tmp_path):
    counts = {"text": 500, "image": 64, "audio": 64}
    digest = "dev-fixture"
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"dev_sha256": digest, "dev_counts": counts}))
    for step, score in ((40, 0.8), (20, 0.8), (10, 0.7)):
        label = f"checkpoint-{step}"
        path = tmp_path / f"{label}.json"
        path.write_text(
            json.dumps(
                {
                    "label": label,
                    "dev_sha256": digest,
                    "macro_value_accuracy": score,
                    "splits": {modality: {"items": n, "leaf_value_em": score} for modality, n in counts.items()},
                }
            )
        )
    assert freeze_selection(tmp_path, [40, 20, 10], proof, tmp_path / "picked.json")["selected"] == "checkpoint-20"

    first = tmp_path / "checkpoint-10.json"
    changed = json.loads(first.read_text())
    changed["dev_sha256"] = "another dataset"
    first.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="frozen dev set"):
        freeze_selection(tmp_path, [40, 20, 10], proof, tmp_path / "never.json")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
