"""Score a complete SOB run and bootstrap the official leaderboard composite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from html.parser import HTMLParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
import pyarrow.parquet as pq

SOB_REVISION = "da785a8521c8954283b2989d01e54d80c4e023c6"
DATASET_REVISION = "c118e38abdef6a8e1beba183405c70b28ff7d5a8"
PARQUET_NAMES = {"text": "data-test.parquet", "image": "image-train.parquet", "audio": "audio-train.parquet"}
PARQUET_HASHES = {
    "text": "b86a475557aa65028a0d2c71aac780c8258a2a8cf15cd76e1300d9cc241c81a5",
    "image": "170b0f1bc77895abd904a9e437fb9ace456ccad97073e87421ca38423e0292db",
    "audio": "d068de08f9cec7cd038a97cb9d8604e6df0e8b8bf1ca1eb3d28a1390776cc7f8",
}
EVENT_PREFIXES = ("GATE9A ", "GATE9B ")
SOB_SEED = 902027


def frozen_item_indices(size: int, limit: int | None = None) -> list[int]:
    positions = list(range(size))
    random.Random(SOB_SEED).shuffle(positions)
    return positions[:limit]


class PublishedLeaderboard(HTMLParser):
    """Read the first table on the publisher's full-breakdown page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.table_count = 0
        self.cells = []
        self.cell = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.table_count += 1
        if self.table_count != 1:
            return
        if tag == "tr":
            self.cells = []
        if tag == "td":
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.cells.append("".join(self.cell).strip())
            self.cell = None
        if tag == "tr" and self.table_count == 1 and self.cells and self.cells[0].isdigit():
            rank, model, overall = self.cells[:3]
            self.rows.append((int(rank), model, float(overall.removesuffix("%"))))


def load_module(path: Path, name: str) -> ModuleType:
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the pinned SOB module.")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_sob(sob_root: Path):
    revision = subprocess.check_output(["git", "-C", str(sob_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOB_REVISION:
        raise ValueError(f"Expected SOB revision {SOB_REVISION}, got {revision}.")
    subprocess.run(["git", "-C", str(sob_root), "diff", "HEAD", "--exit-code", "--quiet", "--"], check=True)
    evaluator = load_module(sob_root / "evaluate.py", "_sob_evaluator")
    board = load_module(sob_root.joinpath("scripts", "build_leaderboard.py"), "_sob_leaderboard")
    sys.path.insert(0, str(sob_root))
    try:
        serializer = load_module(sob_root / "sob/common/serialization.py", "_sob_serializer")
        extraction = load_module(sob_root / "utils/utils.py", "_sob_extraction")
    finally:
        sys.path.pop(0)
    return evaluator, board, serializer, extraction


def read_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_official_rows(parquet_dir: Path, sizes: dict[str, int]):
    official = {}
    for modality, name in PARQUET_NAMES.items():
        path = parquet_dir / name
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != PARQUET_HASHES[modality]:
            raise ValueError(f"The {modality} split does not match SOB dataset revision {DATASET_REVISION}.")
        rows = pq.read_table(path).to_pylist()
        if len(rows) != sizes[modality]:
            raise ValueError(f"The {modality} split has {len(rows)} rows, expected {sizes[modality]}.")
        official[modality] = rows
    return official


def load_generation_log(path: Path, official: dict[str, list[dict]]) -> tuple[dict, dict]:
    by_index = {modality: {} for modality in official}
    timings = {modality: [] for modality in official}
    with path.open() as handle:
        for line in handle:
            prefix = next((value for value in EVENT_PREFIXES if line.startswith(value)), None)
            if prefix is None:
                continue
            event = json.loads(line.removeprefix(prefix))
            if event.get("modality") not in official:
                continue
            modality = event["modality"]
            if event["event"] == "batch":
                if event["mode"] != "off":
                    raise ValueError(f"Unexpected generation mode for {modality}: {event['mode']}")
                timings[modality].append((event["n"], event["seconds"]))
            if event["event"] != "row":
                continue
            if event["mode"] != "off" or event["thinking_tokens"] or event.get("thinking_marker", False):
                raise ValueError(f"Expected thinking-OFF generation for {modality}.")
            index = event["index"]
            if index in by_index[modality] or not 0 <= index < len(official[modality]):
                raise ValueError(f"Repeated or invalid physical row index for {modality}: {index}")
            if official[modality][index]["record_id"] != event["record_id"]:
                raise ValueError(f"Record ID disagrees with the physical row index for {modality}: {index}")
            by_index[modality][index] = event

    results = {}
    run_metrics = {}
    for modality, rows in by_index.items():
        expected = len(official[modality])
        if len(rows) != expected:
            raise ValueError(f"{modality} has {len(rows)} generations, expected {expected}.")
        results[modality] = [rows[index] for index in range(expected)]
        run_metrics[modality] = {
            "mean_thinking_tokens": 0,
            "length_cap_count": sum(row.get("finish_reason") == "length" for row in rows.values()),
        }
        if timings[modality]:
            n = sum(count for count, _ in timings[modality])
            if n != expected:
                raise ValueError(f"{modality} has batch timings for {n} generations, expected {expected}.")
            run_metrics[modality]["seconds_per_item"] = sum(seconds for _, seconds in timings[modality]) / n
    return results, run_metrics


def score_log(path, official, scratch, model_id, serializer, extraction):
    generations, run_metrics = load_generation_log(path, official)
    for modality, rows in official.items():
        with (scratch / f"{modality}.jsonl").open("w") as handle:
            for row, generation in zip(rows, generations[modality], strict=True):
                record = serializer.build_eval_record(
                    row,
                    extraction.extract_json(generation["response"]),
                    model_id,
                    modality,
                    generation.get("prompt_tokens", 0),
                    generation.get("output_tokens", 0),
                    run_metrics[modality].get("seconds_per_item", 0),
                )
                handle.write(json.dumps(record) + "\n")
    return run_metrics


def verify_response_membership(response_path, official_rows, serializer, canonical_json, modality):
    def identity(record):
        metadata = record["metadata"]
        return (
            metadata["record_id"],
            metadata.get("schema_complexity"),
            metadata["difficulty"],
            canonical_json(record["input"]),
            canonical_json(record["output"]["ground_truth"]),
        )

    expected = Counter(
        identity(serializer.build_eval_record(row, None, "", modality, 0, 0, 0)) for row in official_rows
    )
    if expected != Counter(identity(record) for record in read_jsonl(response_path)):
        raise ValueError(f"{modality} response rows differ from the pinned evaluation records.")


def item_identity(record, canonical_json):
    return (
        record["metadata"]["record_id"],
        record["metadata"]["schema_complexity"],
        record["input"]["context"],
        record["input"]["question"],
        canonical_json(record["output"]["ground_truth"]),
    )


def item_scores(records, scored, canonical_json):
    groups = defaultdict(list)
    for record, score in zip(records, scored, strict=True):
        identity = item_identity(record, canonical_json)
        if identity[0] != score["record_id"]:
            raise ValueError("A scored record ID disagrees with its raw response.")
        groups[identity].append((score["difficulty_weight"], score["leaf_value_em"]))
    return groups


def interval(official_evaluator, draws):
    low, high = official_evaluator.percentile_bounds(sorted(draws.tolist()))
    return {"ci95_low": low, "ci95_high": high}


def bootstrap_modality(rows, groups, draws, rng):
    values = np.column_stack(
        [np.asarray([[row[key] for key in keys] for row in rows]).mean(axis=1) for keys in groups.values()]
    )
    weights = np.asarray([row["difficulty_weight"] for row in rows])
    probabilities = np.full(len(rows), 1 / len(rows))
    weighted_values = values * weights[:, None]
    unweighted = []
    weighted = []
    for offset in range(0, draws, 128):
        counts = rng.multinomial(len(rows), probabilities, size=min(128, draws - offset)).astype(np.float64)
        unweighted.append((counts @ values) / len(rows))
        draw_weights = (counts @ weights)[:, None]
        weighted.append(
            np.divide(
                counts @ weighted_values,
                draw_weights,
                out=np.zeros((len(counts), len(groups))),
                where=draw_weights > 0,
            )
        )
    return {"overall": np.concatenate(unweighted), "overall_weighted": np.concatenate(weighted)}


def build_modality_metrics(payload, rows, evaluator, draws, rng):
    groups = {name: [name] for name in evaluator.METRIC_DISPLAY_NAMES}
    groups.update(evaluator.CATEGORIES)
    bootstrap = bootstrap_modality(rows, groups, draws, rng)
    for kind, samples in bootstrap.items():
        summary = payload["summary"][kind]
        for i, name in enumerate(groups):
            if name in evaluator.CATEGORIES:
                score = summary["category_scores"][name]
            elif name in summary["metrics"]:
                score = summary["metrics"][name]
            else:
                mean = evaluator.weighted_mean if kind == "overall_weighted" else evaluator.arithmetic_mean
                score = {"mean": mean(rows, name), "metric_name": evaluator.METRIC_DISPLAY_NAMES[name]}
                summary["metrics"][name] = score
            score.update(interval(evaluator, samples[:, i]))
    return dict(zip(groups, bootstrap["overall_weighted"].T, strict=True))


def aggregate_leaderboard(board, evaluator, summaries, samples, draws):
    means = {
        modality: {name: row["mean"] for name, row in summary["summary"]["overall_weighted"]["metrics"].items()}
        for modality, summary in summaries.items()
    }
    load_original = board.load_weighted_metrics
    try:
        board.load_weighted_metrics = lambda modality, _model: means.get(modality)
        point = board.compute_row("")
        intervals = {name: [] for name, value in point.items() if isinstance(value, (int, float))}
        for index in range(draws):
            means = {
                modality: {name: sample[index] for name, sample in metrics.items()}
                for modality, metrics in samples.items()
            }
            row = board.compute_row("")
            for name, results in intervals.items():
                results.append(row[name])
    finally:
        board.load_weighted_metrics = load_original
    return {
        name: {"mean": point[name], **interval(evaluator, np.asarray(results))} for name, results in intervals.items()
    }


def code_rank(board, overall, value_accuracy):
    def ranking_key(row):
        return (-round(row["overall_adj"], 4), -(row["value_accuracy"] or 0))

    ordered = sorted(
        ((model, score) for model in board.discover_model_dirs() if (score := board.compute_row(model))),
        key=lambda entry: ranking_key(entry[1]),
    )
    key = ranking_key({"overall_adj": overall, "value_accuracy": value_accuracy})
    return {
        "rank_low": 1 + sum(ranking_key(row) < key for _, row in ordered),
        "rank_high": 1 + sum(ranking_key(row) <= key for _, row in ordered),
        "existing_entries": len(ordered),
        "leader_id": ordered[0][0],
    }


def publisher_rank(snapshot: Path, overall: float):
    parser = PublishedLeaderboard()
    content = snapshot.read_bytes()
    parser.feed(content.decode("utf-8"))
    rank_sequence = [rank for rank, _, _ in parser.rows]
    if not rank_sequence or rank_sequence != list(range(1, len(rank_sequence) + 1)):
        raise ValueError("Could not read the publisher's ranked full-breakdown table.")
    candidate = round(overall * 100, 1)
    existing = [value for _, _, value in parser.rows]
    return {
        "rank_low": 1 + sum(value > candidate for value in existing),
        "rank_high": 1 + sum(value >= candidate for value in existing),
        "existing_entries": len(existing),
        "leader": parser.rows[0][1],
        "leader_rounded_percent": parser.rows[0][2],
        "candidate_rounded_percent": candidate,
        "snapshot_sha256": hashlib.sha256(content).hexdigest(),
    }


def score_candidate(args, official, evaluator, board, serializer, extraction, rng):
    summaries = {}
    samples = {}
    grouped_scores = {}
    with TemporaryDirectory(prefix="halo-sob-responses-") as work:
        responses = args.responses_dir or Path(work)
        if args.generation_log:
            run_metrics = score_log(args.generation_log, official, responses, args.model_id, serializer, extraction)
        else:
            run_metrics = {}
        for modality, labels in official.items():
            source = responses / f"{modality}.jsonl"
            if args.responses_dir:
                verify_response_membership(source, labels, serializer, evaluator.canonical_json, modality)
            records, quality = evaluator.evaluate_file(source, modality)
            payload = evaluator.build_summary(
                source, records, quality, bootstrap_samples=0, seed=args.seed, top_k_errors=20, modality=modality
            )
            payload.pop("response_file")
            if modality in run_metrics:
                payload["generation"] = run_metrics[modality]
            summaries[modality] = payload
            rows = [record.row for record in records]
            samples[modality] = build_modality_metrics(payload, rows, evaluator, args.bootstrap_samples, rng)
            if args.paired_vs_leader:
                grouped_scores[modality] = item_scores(read_jsonl(source), rows, evaluator.canonical_json)
    headline = aggregate_leaderboard(board, evaluator, summaries, samples, args.bootstrap_samples)
    return summaries, headline, grouped_scores


def load_paired_reference(board, model_id, modality, labels, evaluator, serializer):
    folder = board.EVAL_DIR / modality / model_id
    summary = json.loads((folder / "eval_summary.json").read_text())
    checkout = board.REPO.resolve()
    raw_path = (checkout / summary["response_file"]).resolve()
    if not raw_path.is_relative_to(checkout):
        raise ValueError("The published reference response must be inside the pinned SOB checkout.")

    schemas = {}
    for label in labels:
        record = serializer.build_eval_record(label, None, "", modality, 0, 0, 0)
        key = item_identity(record, evaluator.canonical_json)
        schema = record["input"]["json_schema"]
        if schemas.setdefault(key, schema) != schema:
            raise ValueError("Duplicate pinned evaluation identities have different schemas.")

    recorded = read_jsonl(folder / "eval_records.jsonl")
    groups = defaultdict(list)
    normalized_schemas = 0
    for raw, archived in zip(read_jsonl(raw_path), recorded, strict=True):
        identity = item_identity(raw, evaluator.canonical_json)
        if identity not in schemas:
            raise ValueError("A published reference response has no matching pinned evaluation identity.")
        original = evaluator.evaluate_record(raw, modality).row
        for field in ("record_id", "difficulty_weight", "leaf_value_em"):
            if original[field] != archived[field]:
                raise ValueError(f"Published metric {field} disagrees with the rescored reference item.")
        if raw["input"]["json_schema"] != schemas[identity]:
            pinned = {**raw, "input": {**raw["input"], "json_schema": schemas[identity]}}
            rescored = evaluator.evaluate_record(pinned, modality).row
            if rescored["leaf_value_em"] != original["leaf_value_em"]:
                raise ValueError("A published schema change affects its pinned Value Accuracy.")
            normalized_schemas += 1
        groups[identity].append((original["difficulty_weight"], original["leaf_value_em"]))
    return groups, normalized_schemas


def paired_value_accuracy(candidate, reference, evaluator, draws, rng):
    if {identity: len(scores) for identity, scores in candidate.items()} != {
        identity: len(scores) for identity, scores in reference.items()
    }:
        raise ValueError("The candidate and published reference do not have the same evaluation identities.")
    deltas = []
    ambiguous = 0
    duplicates = 0
    for identity, candidate_scores in candidate.items():
        reference_scores = reference[identity]
        weights = {weight for weight, _ in candidate_scores + reference_scores}
        if len(weights) != 1:
            raise ValueError("The paired rows disagree on their schema-complexity weight.")
        weight = next(iter(weights))
        candidate_values = [value for _, value in candidate_scores]
        reference_values = [value for _, value in reference_scores]
        duplicates += len(candidate_scores) > 1
        if len(set(candidate_values)) > 1 and len(set(reference_values)) > 1:
            ambiguous += 1
            continue
        # A constant score on either side fixes the delta multiset for duplicate identities.
        deltas.extend(
            {"difficulty_weight": weight, "delta": left - right}
            for left, right in zip(sorted(candidate_values), sorted(reference_values), strict=True)
        )
    if ambiguous:
        return {"status": "unavailable", "ambiguous_duplicate_groups": ambiguous, "duplicate_groups": duplicates}
    samples = bootstrap_modality(deltas, {"delta": ["delta"]}, draws, rng)["overall_weighted"][:, 0]
    return {
        "status": "paired",
        "num_items": len(deltas),
        "duplicate_groups": duplicates,
        "mean": evaluator.weighted_mean(deltas, "delta"),
        **interval(evaluator, samples),
    }


def build_paired_comparisons(args, official, grouped_scores, evaluator, board, serializer, leader_id):
    comparisons = {}
    rng = np.random.default_rng(args.seed + 2)
    for modality, labels in official.items():
        reference, normalized = load_paired_reference(board, leader_id, modality, labels, evaluator, serializer)
        comparisons[modality] = paired_value_accuracy(
            grouped_scores[modality], reference, evaluator, args.bootstrap_samples, rng
        )
        comparisons[modality]["reference_schema_representations_differ"] = normalized
    return {"reference_model_id": leader_id, "seed": args.seed + 2, "modalities": comparisons}


def score_reference(args, official, evaluator, board, model_id, modalities, rng):
    summaries = {}
    samples = {}
    for modality in modalities:
        folder = board.EVAL_DIR / modality / model_id
        payload = json.loads((folder / "eval_summary.json").read_text())
        payload.pop("response_file", None)
        rows = list(read_jsonl(folder / "eval_records.jsonl"))
        if Counter(row["record_id"] for row in rows) != Counter(row["record_id"] for row in official[modality]):
            raise ValueError(f"Published scored items for {model_id} differ from the pinned {modality} evaluation.")
        # Refuse a composite if its historical summary and per-item metrics disagree.
        for name, score in payload["summary"]["overall_weighted"]["metrics"].items():
            if not math.isclose(evaluator.weighted_mean(rows, name), score["mean"], abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"Published {modality} metric {name} for {model_id} differs from its scored items.")
        summaries[modality] = payload
        samples[modality] = build_modality_metrics(payload, rows, evaluator, args.bootstrap_samples, rng)
    return summaries, samples


def build_references(args, official, evaluator, board, leader_id, rng):
    leader, samples = score_reference(args, official, evaluator, board, leader_id, official, rng)
    display_names = board.load_display_names()
    split_leaders = {}
    for modality in official:
        values = [
            (row["leaf_value_em"], name)
            for name in board.discover_model_dirs()
            if (row := board.load_weighted_metrics(modality, name))
        ]
        _, model_id = max(values)
        if model_id == leader_id:
            summary = leader[modality]
        else:
            summary, _ = score_reference(args, official, evaluator, board, model_id, [modality], rng)
            summary = summary[modality]
        split_leaders[modality] = {
            "model": display_names.get(model_id, model_id),
            "model_id": model_id,
            "value_accuracy": summary["summary"]["overall_weighted"]["metrics"]["leaf_value_em"],
        }
    return {
        "overall_leader": {
            "model": display_names.get(leader_id, leader_id),
            "model_id": leader_id,
            "leaderboard": aggregate_leaderboard(board, evaluator, leader, samples, args.bootstrap_samples),
            "modalities": leader,
        },
        "split_leaders": split_leaders,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sob-root", type=Path, required=True)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--generation-log", type=Path)
    source.add_argument("--responses-dir", type=Path)
    parser.add_argument("--leaderboard-html", type=Path)
    parser.add_argument("--paired-vs-leader", action="store_true")
    parser.add_argument("--model-id", default="stock-mini")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=902028)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100")
    return args


def main():
    args = parse_args()
    evaluator, board, serializer, extraction = load_sob(args.sob_root.resolve())
    sizes = dict(zip(board.MODALITIES, (board.N_T, board.N_I, board.N_A), strict=True))
    official = load_official_rows(args.parquet_dir, sizes)
    candidate_rng = np.random.default_rng(args.seed + 1)
    reference_rng = np.random.default_rng(args.seed)
    modalities, leaderboard, grouped_scores = score_candidate(
        args, official, evaluator, board, serializer, extraction, candidate_rng
    )
    overall = leaderboard["overall_adj"]["mean"]
    rank = code_rank(board, overall, leaderboard["value_accuracy"]["mean"])
    payload = {
        "scorer_revision": SOB_REVISION,
        "dataset_revision": DATASET_REVISION,
        "model_id": args.model_id,
        "bootstrap": {
            "draws": args.bootstrap_samples,
            "candidate_seed": args.seed + 1,
            "reference_seed": args.seed,
            "strata": list(official),
        },
        "leaderboard": leaderboard,
        "rank_against_code_snapshot": rank,
        "modalities": modalities,
        "references": build_references(args, official, evaluator, board, rank["leader_id"], reference_rng),
    }
    if args.leaderboard_html:
        payload["rank_against_publisher"] = publisher_rank(args.leaderboard_html, overall)
    if args.paired_vs_leader:
        payload["paired_value_accuracy_vs_overall_leader"] = build_paired_comparisons(
            args, official, grouped_scores, evaluator, board, serializer, rank["leader_id"]
        )
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"Overall {overall:.4%} with 95% CI "
        f"{leaderboard['overall_adj']['ci95_low']:.4%}–{leaderboard['overall_adj']['ci95_high']:.4%}."
    )


if __name__ == "__main__":
    main()
