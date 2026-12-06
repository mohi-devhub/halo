"""Verify the dual-floor gate on frozen SOB and math dev scores."""

import json

import pytest

from scripts.competition.sob_mode_selection import LEADERBOARD_CODE_SHA256, freeze_mode_selection

DEV_COUNTS = {"text": 500, "image": 64, "audio": 64}
DEV_SHA256 = "sob-dev-fixture"
MATH_DEV_SHA256 = "math-dev-fixture"


def write_score(directory, label, *, sob=None, math=None, math_digest=MATH_DEV_SHA256):
    row = {"label": label}
    if sob is not None:
        row.update(
            dev_sha256=DEV_SHA256,
            leaderboard_code_sha256=LEADERBOARD_CODE_SHA256,
            sob={"overall_adj": sob, "coverage": 1, "splits": {k: {"items": n} for k, n in DEV_COUNTS.items()}},
        )
    if math is not None:
        row.update(math_dev_sha256=math_digest, math={"items": 100, "correct": math})
    (directory / f"{label}.json").write_text(json.dumps(row))


@pytest.fixture
def frozen_dev(tmp_path):
    sob_proof = tmp_path / "sob-proof.json"
    sob_proof.write_text(json.dumps({"dev_sha256": DEV_SHA256, "dev_counts": DEV_COUNTS, "development_overlap": 0}))
    math_proof = tmp_path / "math-proof.json"
    math_proof.write_text(json.dumps({"math_dev_sha256": MATH_DEV_SHA256, "math_dev_rows": 100}))
    write_score(tmp_path, "stock", math=94)
    write_score(tmp_path, "gate9b-nominee", sob=0.88)
    return sob_proof, math_proof


def test_both_floors_are_required_and_ties_prefer_math_then_earlier_step(tmp_path, frozen_dev):
    for step, sob, math in ((10, 0.875, 85), (20, 0.93, 84), (30, 0.874, 94), (40, 0.875, 86), (50, 0.875, 86)):
        write_score(tmp_path, f"checkpoint-{step}", sob=sob, math=math)
    out = tmp_path / "selection.json"
    result = freeze_mode_selection(tmp_path, [50, 40, 30, 20, 10], *frozen_dev, out)
    assert result["sob_floor"] == 0.875
    assert result["math_floor_correct"] == 85
    actual = {row["step"]: (row["sob_dev_pass"], row["math_dev_pass"]) for row in result["checkpoints"]}
    assert actual == {10: (True, True), 20: (True, False), 30: (False, True), 40: (True, True), 50: (True, True)}
    assert result["selected"] == "checkpoint-40"
    assert result["diagnostic"] is None
    assert json.loads(out.read_text()) == result
    with pytest.raises(FileExistsError):
        freeze_mode_selection(tmp_path, [50, 40, 30, 20, 10], *frozen_dev, out)


def test_no_eligible_checkpoint_preserves_no_selection_and_reports_smallest_shortfall(tmp_path, frozen_dev):
    for step, sob, math in ((10, 0.90, 83), (20, 0.87, 94), (30, 0.95, 84)):
        write_score(tmp_path, f"checkpoint-{step}", sob=sob, math=math)
    result = freeze_mode_selection(tmp_path, [10, 20, 30], *frozen_dev, tmp_path / "selection.json")
    assert result["selected"] is None
    assert result["diagnostic"] == "checkpoint-20"


def test_wrong_dev_digest_cannot_enter_selection(tmp_path, frozen_dev):
    write_score(tmp_path, "checkpoint-10", sob=0.90, math=100, math_digest="another dataset")
    with pytest.raises(ValueError, match="Math scores for checkpoint-10"):
        freeze_mode_selection(tmp_path, [10], *frozen_dev, tmp_path / "selection.json")
    assert not (tmp_path / "selection.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
