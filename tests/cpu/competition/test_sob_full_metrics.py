"""Check full-eval row identity and item-bootstrap semantics."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.competition.sob_full_metrics import (
    bootstrap_modality,
    frozen_item_indices,
    load_generation_log,
    paired_value_accuracy,
    publisher_rank,
)


def test_smoke_selection_matches_the_start_of_full_generation_order():
    order = frozen_item_indices(5000)
    assert sorted(order) == list(range(5000))
    assert frozen_item_indices(5000, 2) == order[:2] == [1245, 4789]


def test_scoring_log_preserves_distinct_physical_rows_with_shared_record_id(tmp_path):
    official = {"text": [{"record_id": "shared"}, {"record_id": "shared"}]}
    row_events = [
        {
            "event": "row",
            "modality": "text",
            "mode": "off",
            "thinking_tokens": 0,
            "record_id": "shared",
            "index": index,
            "response": str(index),
        }
        for index in (1, 0)
    ]
    batch_event = {"event": "batch", "modality": "text", "mode": "off", "n": 2, "seconds": 4}
    log = tmp_path / "generation.log"
    log.write_text("".join(f"GATE9A {json.dumps(row)}\n" for row in [*row_events, batch_event]))

    results, timing = load_generation_log(log, official)
    assert [row["response"] for row in results["text"]] == ["0", "1"]
    assert timing["text"]["seconds_per_item"] == 2

    row_events[1]["index"] = 1
    log.write_text("".join(f"GATE9A {json.dumps(row)}\n" for row in row_events))
    with pytest.raises(ValueError, match="Repeated or invalid physical row index"):
        load_generation_log(log, official)


def test_item_bootstrap_reweights_each_draw_and_shares_draws_across_metrics():
    rows = [
        {"difficulty_weight": 1, "correct": 0, "wrong": 1},
        {"difficulty_weight": 3, "correct": 1, "wrong": 0},
    ]
    groups = {"correct": ["correct"], "wrong": ["wrong"], "category": ["correct", "wrong"]}
    result = bootstrap_modality(rows, groups, 100, np.random.default_rng(47))

    weighted = result["overall_weighted"]
    unweighted = result["overall"]
    assert set(weighted[:, 0]) == {0, 0.75, 1}
    assert set(unweighted[:, 0]) == {0, 0.5, 1}
    assert np.array_equal(weighted[:, 0] + weighted[:, 1], np.ones(100))
    assert np.array_equal(weighted[:, 2], np.full(100, 0.5))


def test_live_rank_bounds_when_website_rounding_hides_the_order(tmp_path):
    snapshot = tmp_path / "leaderboard.html"
    snapshot.write_text(
        "<table><tr><th>Rank</th><th>Model</th><th>Overall</th></tr>"
        "<tr><td>1</td><td>Leader</td><td>87.0%</td></tr>"
        "<tr><td>2</td><td>Runner-up</td><td>86.9%</td></tr></table>"
        "<table><tr><td>1</td><td>Ignore this table</td><td>99.0%</td></tr></table>"
    )
    placement = publisher_rank(snapshot, 0.8692)
    assert placement["rank_low"] == 2
    assert placement["rank_high"] == 3
    assert placement["existing_entries"] == 2


def test_duplicate_pairs_are_permutation_invariant_when_one_side_has_constant_scores():
    def weighted_mean(rows, key):
        total = sum(row["difficulty_weight"] * row[key] for row in rows)
        return total / sum(row["difficulty_weight"] for row in rows)

    evaluator = SimpleNamespace(weighted_mean=weighted_mean, percentile_bounds=lambda draws: (draws[2], draws[-3]))
    candidate = {"repeated": [(1, 0.4), (1, 0.4)], "unique": [(3, 0.9)]}
    reference = {"repeated": [(1, 0.2), (1, 0.6)], "unique": [(3, 0.4)]}
    actual = paired_value_accuracy(candidate, reference, evaluator, 100, np.random.default_rng(47))
    reference["repeated"].reverse()
    permuted = paired_value_accuracy(candidate, reference, evaluator, 100, np.random.default_rng(47))

    assert actual == permuted
    assert actual["status"] == "paired"
    assert actual["num_items"] == 3
    assert actual["mean"] == pytest.approx(0.3)


def test_paired_ci_is_unavailable_when_both_models_vary_within_an_unidentified_duplicate():
    candidate = {"repeated": [(2, 0.3), (2, 0.5)]}
    reference = {"repeated": [(2, 0.2), (2, 0.6)]}
    actual = paired_value_accuracy(candidate, reference, None, 100, np.random.default_rng(47))
    assert actual == {"status": "unavailable", "ambiguous_duplicate_groups": 1, "duplicate_groups": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
