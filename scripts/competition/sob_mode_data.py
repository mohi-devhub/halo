"""Freeze disjoint reasoning prompts and mix verified native Mini traces with SOB."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from scripts.competition.sob_general_probe import END, EOS, MODEL, TEXT, THINK, is_correct, load_general_probe
from scripts.competition.sob_mode_data_prompts import (
    ARITHMETIC_FAMILIES,
    MATH_DEV_ROWS,
    MATH_DEV_SEED,
    RETURN_INTEGER,
    TEACHER_CANDIDATES,
    TEACHER_SEED,
    build_prompt_candidates,
)
from scripts.competition.sob_training_data import (
    MINI_REVISION,
    SOB_FILES,
    SOB_REVISION,
    TOKENIZER_FILES,
    SplitGuard,
    _canonical_json,
    _file_hash,
    _load_tokenizer,
    _split_hash,
    _text_hash,
    _verified_file,
    _write_jsonl,
)

MIX_SEED = 902_309
TEACHER_ROWS = 1_059
SOB_TRAINING_ROWS = 1_941
GENERAL_TRAINING_ROWS = 529
OVERLAP_FIELDS = ("official_eval_overlap", "development_overlap", "general_eval_overlap")
EVAL_SOURCE_COLUMNS = {"data-test": "source_id", "image-train": "source_pdf", "audio-train": "meeting_id"}
SCHEMA_DELIMITER = "\n\nRespond with JSON matching this schema:\n"
NATIVE_RESPONSE = re.compile(
    re.escape(MODEL + THINK)
    + r"(?P<thought>.+?)"
    + re.escape(END + MODEL + TEXT)
    + r"(?P<answer>.+?)"
    + re.escape(END),
    re.DOTALL,
)


def _write_json(path: Path, data) -> str:
    path.write_text(_canonical_json(data) + "\n", encoding="utf-8")
    return _file_hash(path)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _verify_digest(path: Path, digest: str) -> None:
    if _file_hash(path) != digest:
        raise ValueError(f"{path.name} differs from its frozen split proof.")


def _load_native_tokenizer(directory: Path):
    if not (directory / "chat_template.jinja").is_file():
        return _load_tokenizer(directory)
    for remote, digest in TOKENIZER_FILES.values():
        _verify_digest(directory / remote, digest)
    return AutoTokenizer.from_pretrained(directory, local_files_only=True)


def _audit_prompt(row: dict) -> dict:
    prompt = row["prompt"].removesuffix(RETURN_INTEGER)
    question = prompt.split("\n\nA.", maxsplit=1)[0]
    return {
        "record_id": row.get("record_id"),
        "source_id": row.get("record_id"),
        "context": prompt,
        "question": question,
    }


def _load_official_audit_rows(input_dir: Path) -> list[dict]:
    rows = []
    input_dir.mkdir(parents=True, exist_ok=True)
    for split, source_column in EVAL_SOURCE_COLUMNS.items():
        prefix, expected, digest = SOB_FILES[split]
        url = (
            f"https://huggingface.co/datasets/interfaze-ai/sob/resolve/{SOB_REVISION}/{prefix}-00000-of-00001.parquet"
        )
        path = _verified_file(input_dir / f"{split}.parquet", url, digest)
        split_rows = pq.read_table(path, columns=["record_id", source_column, "context", "question"]).to_pylist()
        if len(split_rows) != expected:
            raise ValueError(f"Expected {expected} official {split} rows, found {len(split_rows)}.")
        for row in split_rows:
            row["source_id"] = row.pop(source_column)
        rows.extend(split_rows)
    return rows


def _eligible_prompts(guards: dict[str, SplitGuard], *, development: bool, count: int) -> tuple[list[dict], dict]:
    rows, rejected = [], Counter()
    for candidate in build_prompt_candidates(development=development, limit=count * 2):
        audit = _audit_prompt(candidate)
        for split, guard in guards.items():
            reason = guard.overlap(audit)
            if reason:
                rejected[f"{split}/{reason}"] += 1
                break
        else:
            rows.append({**candidate, "index": len(rows)})
            if len(rows) == count:
                return rows, dict(rejected)
    raise ValueError(f"Too few eligible prompts for development={development}.")


def prepare(general_probe: Path, sob_input_dir: Path, sob_dev: Path, sob_proof: Path, output: Path) -> dict:
    """Write independently verifiable teacher and math dev workloads before generation."""
    prior = json.loads(sob_proof.read_text())
    _verify_digest(sob_dev, prior["dev_sha256"])
    general_eval = load_general_probe(general_probe)
    _verify_digest(general_probe, prior["general_eval_exclusions_file_sha256"])
    sob_rows = _read_jsonl(sob_dev)
    if Counter(row["modality"] for row in sob_rows) != prior["dev_counts"]:
        raise ValueError("SOB development rows differ from the recorded split.")
    guards = {
        "official_sob": SplitGuard.from_rows(_load_official_audit_rows(sob_input_dir)),
        "sob_dev": SplitGuard.from_rows(sob_rows),
        "general_eval": SplitGuard.from_rows([_audit_prompt(row) for row in general_eval]),
    }
    dev, dev_rejections = _eligible_prompts(guards, development=True, count=MATH_DEV_ROWS)
    guards["math_dev"] = SplitGuard.from_rows([_audit_prompt(row) for row in dev])
    teacher, teacher_rejections = _eligible_prompts(guards, development=False, count=TEACHER_CANDIDATES)
    output.mkdir(parents=True, exist_ok=True)
    proof = {
        "sob_proof_sha256": _file_hash(sob_proof),
        "sob_dev_sha256": prior["dev_sha256"],
        "general_eval_sha256": prior["general_eval_exclusions_file_sha256"],
        "math_dev_sha256": _write_json(output / "math-dev.json", dev),
        "math_dev_rows": len(dev),
        "math_dev_seed": MATH_DEV_SEED,
        "math_dev_families": dict(Counter(row["family"] for row in dev)),
        "math_dev_rejections": dev_rejections,
        "teacher_prompts_sha256": _write_json(output / "teacher-prompts.json", teacher),
        "teacher_prompt_rows": len(teacher),
        "teacher_prompt_seed": TEACHER_SEED,
        "teacher_prompt_families": dict(Counter(row["family"] for row in teacher)),
        "teacher_prompt_rejections": teacher_rejections,
    }
    _write_json(output / "prompt-proof.json", proof)
    return proof


def _audit_inherited(row: dict) -> dict:
    messages = json.loads(row["messages"])
    if row["modality"] == "text":
        system, user, _ = messages
        if system["role"] != "system" or user["role"] != "user" or row["reasoning_effort"] != "none":
            raise ValueError("Inherited SOB rows must use their frozen thinking-OFF native prompt.")
        passage, schema_marker, _ = user["content"].rpartition(SCHEMA_DELIMITER)
        context, question_marker, question = passage.removeprefix("Context:\n").rpartition("\n\nQuestion: ")
        if not schema_marker or not question_marker:
            raise ValueError("Inherited SOB prompt did not preserve its context and question.")
    elif row["modality"] == "general":
        user, assistant = messages
        question = user["content"]
        context = question + "\n" + assistant["content"]
    else:
        raise ValueError(f"Unexpected inherited modality {row['modality']}.")
    if _text_hash(context) != row["context_sha256"] or _text_hash(question) != row["question_sha256"]:
        raise ValueError("Inherited context or question hash differs after native prompt parsing.")
    return {"record_id": row["record_id"], "source_id": row["source_id"], "context": context, "question": question}


def verified_trace(prompt: dict, sample: dict, tokenizer, max_row_tokens: int) -> tuple[dict | None, str | None]:
    """Validate the answer, native generation boundaries, and exact supervised token replay."""
    if sample["finish_reason"] != "stop":
        return None, "incomplete_generation"
    output_ids = sample["output_token_ids"]
    eos = tokenizer.convert_tokens_to_ids(EOS)
    if not output_ids or (output_ids[-1] != eos and sample["stop_reason"] != eos):
        return None, "missing_sampling_eos"
    raw = sample["raw"]
    if tokenizer.decode(output_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != raw:
        return None, "decode_mismatch"
    match = NATIVE_RESPONSE.fullmatch(raw.removesuffix(EOS))
    if not match or not match["thought"].strip() or "<|" in (match["thought"] + match["answer"]):
        return None, "bad_native_blocks"
    if not is_correct("math", match["answer"].strip(), prompt["gold"]):
        return None, "wrong_answer_or_format"
    prompt_message = {"role": "user", "content": prompt["prompt"]}
    messages = [
        prompt_message,
        {"role": "assistant", "reasoning_content": match["thought"], "content": match["answer"]},
    ]
    prefix = tokenizer.apply_chat_template(
        [prompt_message], tokenize=False, add_generation_prompt=True, reasoning_effort="high"
    )
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort="high")
    native_ids = tokenizer.encode(rendered, add_special_tokens=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    completion = output_ids if output_ids[-1] == eos else [*output_ids, eos]
    if native_ids != prefix_ids + completion:
        return None, "token_roundtrip_mismatch"
    if len(native_ids) > max_row_tokens:
        return None, "over_training_window"
    question = _audit_prompt(prompt)["question"]
    return {
        "record_id": prompt["record_id"],
        "source_id": prompt["record_id"],
        "source_split": "gate9c-stock-distilled",
        "source_row": prompt["index"],
        "modality": "reasoning",
        "reasoning_effort": "high",
        "reasoning_family": prompt["family"],
        "messages": _canonical_json(messages),
        "tools": "[]",
        "rendered_tokens": len(native_ids),
        "context_sha256": _text_hash(question),
        "question_sha256": _text_hash(question),
    }, None


def _check_indices(rows: list[dict], expected_count: int) -> None:
    indices = [row["index"] for row in rows]
    if any(type(index) is not int for index in indices) or sorted(indices) != list(range(expected_count)):
        raise ValueError("Expected exactly one row per frozen prompt index.")


def _validate_teacher(
    prepared: Path, teacher: Path, proof: dict, tokenizer, max_row_tokens: int
) -> tuple[list[dict], dict]:
    prompt_file = prepared / "teacher-prompts.json"
    _verify_digest(prompt_file, proof["teacher_prompts_sha256"])
    prompts = json.loads(prompt_file.read_text())
    samples = _read_jsonl(teacher)
    _check_indices(prompts, proof["teacher_prompt_rows"])
    _check_indices(samples, len(prompts))
    sample_by_index = {sample["index"]: sample for sample in samples}
    accepted, rejected = [], Counter()
    for row in prompts:
        candidate, failure = verified_trace(row, sample_by_index[row["index"]], tokenizer, max_row_tokens)
        if candidate is None:
            rejected[failure] += 1
            continue
        accepted.append(candidate)
    return accepted, dict(rejected)


def mix(prepared: Path, teacher: Path, sob_train: Path, sob_proof: Path, tokenizer_dir: Path, output: Path) -> dict:
    """Assemble audited rows and stamp the data for the unchanged Halo native bake."""
    prior = json.loads(sob_proof.read_text())
    prompt_proof = json.loads((prepared / "prompt-proof.json").read_text())
    _verify_digest(sob_proof, prompt_proof["sob_proof_sha256"])
    _verify_digest(sob_train, prior["train_sha256"])
    if any(prior[field] != 0 for field in OVERLAP_FIELDS):
        raise ValueError("Inherited SOB and general data must have clean development and evaluation proofs.")
    math_dev_path = prepared / "math-dev.json"
    _verify_digest(math_dev_path, prompt_proof["math_dev_sha256"])
    math_dev = json.loads(math_dev_path.read_text())
    _check_indices(math_dev, prompt_proof["math_dev_rows"])
    math_guard = SplitGuard.from_rows([_audit_prompt(row) for row in math_dev])
    inherited = _read_jsonl(sob_train)
    inherited_counts = Counter(row["modality"] for row in inherited)
    expected = {"text": prior["sob_selected_training_rows"], "general": prior["general_selected_training_rows"]}
    if inherited_counts != expected or inherited_counts["general"] != GENERAL_TRAINING_ROWS:
        raise ValueError("Inherited data do not match the audited Gate 9b mix.")
    sob, general, math_rejections = [], [], Counter()
    for row in inherited:
        reason = math_guard.overlap(_audit_inherited(row))
        if reason:
            math_rejections[row["modality"] + "/" + reason] += 1
        elif row["modality"] == "text":
            sob.append(row)
        else:
            general.append(row)
    if len(general) != GENERAL_TRAINING_ROWS or len(sob) < SOB_TRAINING_ROWS:
        raise ValueError(f"Math development overlap prevents assembly of the frozen mix: {dict(math_rejections)}.")
    rng = random.Random(MIX_SEED)
    selected_sob = rng.sample(sob, SOB_TRAINING_ROWS)
    tokenizer = _load_native_tokenizer(tokenizer_dir)
    accepted, teacher_rejections = _validate_teacher(
        prepared, teacher, prompt_proof, tokenizer, prior["max_row_tokens"]
    )
    if len(accepted) < TEACHER_ROWS:
        raise ValueError(f"Need {TEACHER_ROWS} correct trace replays, found {len(accepted)}: {teacher_rejections}.")
    selected_teacher = rng.sample(accepted, TEACHER_ROWS)
    combined = selected_sob + selected_teacher + general
    if len({row["record_id"] for row in combined}) != len(combined):
        raise ValueError("Training set contains repeated record IDs.")
    rng.shuffle(combined)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        proof = {
            **prior,
            **prompt_proof,
            "mode_mix_seed": MIX_SEED,
            "prior_train_sha256": prior["train_sha256"],
            "math_dev_overlap": 0,
            "math_dev_inherited_rejections": dict(math_rejections),
            "teacher_output_sha256": _file_hash(teacher),
            "teacher_model": "thinkingmachines/Inkling-2-Mini",
            "teacher_model_revision": MINI_REVISION,
            "teacher_valid_rows": len(accepted),
            "teacher_rejections": teacher_rejections,
            "teacher_selected_training_rows": len(selected_teacher),
            "teacher_selected_arithmetic_rows": sum(
                row["reasoning_family"] in ARITHMETIC_FAMILIES for row in selected_teacher
            ),
            "teacher_selected_families": dict(Counter(row["reasoning_family"] for row in selected_teacher)),
            "sob_selected_training_rows": len(selected_sob),
            "sob_selected_training_tokens": sum(row["rendered_tokens"] for row in selected_sob),
            "general_fraction": len(general) / len(combined),
            "teacher_fraction": len(selected_teacher) / len(combined),
            "licences": {
                **prior["licences"],
                "Gate 9c reasoning prompts": ["Original procedural prompts with independently computed answers"],
                "Stock Inkling 2 Mini teacher weights": [
                    "Apache-2.0",
                    "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
                ],
            },
            "training_rows": len(combined),
            "training_tokens": sum(row["rendered_tokens"] for row in combined),
            "train_sha256": _write_jsonl(work / "train.jsonl", combined),
            "train_membership_sha256": _split_hash(combined, ("source_split", "record_id", "context_sha256")),
        }
        (work / "proof.json").write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in ("train.jsonl", "proof.json"):
            (work / name).replace(output / name)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare_stage = stages.add_parser("prepare", help="Freeze original teacher prompts and held-out math.")
    prepare_stage.add_argument("--general-probe", type=Path, required=True)
    prepare_stage.add_argument("--sob-input-dir", type=Path, required=True)
    prepare_stage.add_argument("--sob-dev", type=Path, required=True)
    prepare_stage.add_argument("--sob-proof", type=Path, required=True)
    prepare_stage.add_argument("--output", type=Path, required=True)
    mix_stage = stages.add_parser("mix", help="Verify traces and build the mode-conditioned training set.")
    mix_stage.add_argument("--prepared", type=Path, required=True)
    mix_stage.add_argument("--teacher", type=Path, required=True)
    mix_stage.add_argument("--sob-train", type=Path, required=True)
    mix_stage.add_argument("--sob-proof", type=Path, required=True)
    mix_stage.add_argument("--tokenizer-dir", type=Path, required=True)
    mix_stage.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        result = prepare(args.general_probe, args.sob_input_dir, args.sob_dev, args.sob_proof, args.output)
    else:
        result = mix(args.prepared, args.teacher, args.sob_train, args.sob_proof, args.tokenizer_dir, args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
