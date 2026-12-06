"""Build source-disjoint SOB SFT and development splits from pinned public inputs."""

import argparse
import gzip
import hashlib
import heapq
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pyarrow.parquet as pq
from jsonschema import Draft7Validator
from transformers import PreTrainedTokenizerFast

SOB_REVISION = "c118e38abdef6a8e1beba183405c70b28ff7d5a8"
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SCORER_REVISION = "da785a8521c8954283b2989d01e54d80c4e023c6"
OASST_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
SOB_FILES = {
    "data-test": ("data/test", 5000, "b86a475557aa65028a0d2c71aac780c8258a2a8cf15cd76e1300d9cc241c81a5"),
    "data-train": ("data/train", 17699, "c189005c69319e15c63ec2bb27fbf523d04004537d3d7b8e2a79f65a560a7882"),
    "data-validation": (
        "data/validation",
        1966,
        "287bb57ce1eeb09c89f0520c9991a9cfedf03244c4c030b697047c71031f0837",
    ),
    "image-train": ("image/train", 209, "170b0f1bc77895abd904a9e437fb9ace456ccad97073e87421ca38423e0292db"),
    "audio-train": ("audio/train", 115, "d068de08f9cec7cd038a97cb9d8604e6df0e8b8bf1ca1eb3d28a1390776cc7f8"),
}
MINI_VOCABULARY_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
TOKENIZER_FILES = {
    "tokenizer.json": ("tokenizer.json", MINI_VOCABULARY_SHA256),
    "mini-chat-template.jinja": (
        "chat_template.jinja",
        "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    ),
}
OASST_ARCHIVE = "2023-04-12_oasst_ready.trees.jsonl.gz"
OASST_SHA256 = "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7"
WORDS = re.compile(r"[^\W_]+")
SHINGLE_WIDTH = 5
MIN_SHINGLES = 8
NEAR_NUMERATOR = 9
NEAR_DENOMINATOR = 10
DEV_SEED = 902_028
TRAIN_SEED = 902_029
TEXT_DEV_ROWS = 500
PROCEDURAL_DEV_ROWS = 64
NATIVE_OPEN = "<|message_model|><|content_text|>"
NATIVE_CLOSE = "<|end_message|><|content_model_end_sampling|>"
# The SOB prompt is copyright 2026 JigsawStack, Inc. and carries the MIT notice in the data proof.
SOB_SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Return a valid JSON object that strictly follows the given JSON schema. "
    "Do not output anything except the JSON object.\n\n"
    "Rules:\n"
    "- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.\n"
    "- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.\n"
    "- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.\n"
    "- Follow the schema exactly: Use only the keys defined in the schema and ensure correct data types.\n"
    "- Include all required fields: Every field listed as required in the schema must appear in the JSON.\n"
    "- If unknown, return null: If the context does not contain the answer, set the field value to null instead of guessing."
)


def _sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _words(value: str) -> list[str]:
    return WORDS.findall(unicodedata.normalize("NFKC", value).casefold())


def _text_hash(value: str) -> str:
    return _sha256(" ".join(_words(value)))


def _shingles(document: str) -> frozenset[str]:
    words = _words(document)
    return frozenset(" ".join(words[start : start + SHINGLE_WIDTH]) for start in range(len(words) - SHINGLE_WIDTH + 1))


def _overlap_required(size: int) -> int:
    return (NEAR_NUMERATOR * size + NEAR_DENOMINATOR - 1) // NEAR_DENOMINATOR


class ContextOverlap:
    """Match 5-word shingle containment with an exhaustive prefix filter."""

    def __init__(self, documents: list[str]):
        self.references = [_shingles(document) for document in documents]
        self.all_postings: dict[str, list[int]] = defaultdict(list)
        self.prefix_postings: dict[str, list[int]] = defaultdict(list)
        for index, shingles in enumerate(self.references):
            if len(shingles) >= MIN_SHINGLES:
                for shingle in shingles:
                    self.all_postings[shingle].append(index)
        for index, shingles in enumerate(self.references):
            if len(shingles) >= MIN_SHINGLES:
                for shingle in self._prefix(shingles):
                    self.prefix_postings[shingle].append(index)

    def _prefix(self, shingles: frozenset[str]) -> list[str]:
        size = len(shingles) - _overlap_required(len(shingles)) + 1
        return heapq.nsmallest(size, shingles, key=lambda term: (len(self.all_postings.get(term, ())), term))

    def matches(self, document: str) -> bool:
        """Return whether a reference shares at least 90% of the shorter shingle set."""
        shingles = _shingles(document)
        size = len(shingles)
        if size < MIN_SHINGLES:
            return False
        # Any valid match must touch the shorter document's prefix.
        candidates = {
            index
            for shingle in shingles
            for index in self.prefix_postings.get(shingle, ())
            if len(self.references[index]) <= size
        }
        candidates.update(
            index
            for shingle in self._prefix(shingles)
            for index in self.all_postings.get(shingle, ())
            if len(self.references[index]) > size
        )
        return any(
            len(shingles & self.references[index]) >= _overlap_required(min(size, len(self.references[index])))
            for index in candidates
        )


@dataclass(frozen=True)
class SplitGuard:
    record_ids: frozenset[str]
    source_ids: frozenset[str]
    context_hashes: frozenset[str]
    question_hashes: frozenset[str]
    contexts: ContextOverlap

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "SplitGuard":
        return cls(
            frozenset(row["record_id"] for row in rows if row.get("record_id")),
            frozenset(row["source_id"] for row in rows if row.get("source_id")),
            frozenset(_text_hash(row["context"]) for row in rows if row.get("context")),
            frozenset(_text_hash(row["question"]) for row in rows if row.get("question")),
            ContextOverlap(list(dict.fromkeys(row["context"] for row in rows if row.get("context")))),
        )

    def overlap(self, row: dict) -> str | None:
        """Return the first disjointness check the row fails."""
        if row.get("record_id") in self.record_ids:
            return "record_id"
        if row.get("source_id") in self.source_ids:
            return "source_id"
        if _text_hash(row["context"]) in self.context_hashes:
            return "context_hash"
        if _text_hash(row["question"]) in self.question_hashes:
            return "question_hash"
        if self.contexts.matches(row["context"]):
            return "near_context"
        if self.contexts.matches(row["question"]):
            return "near_question_to_context"
        return None


def _verified_file(path: Path, url: str, expected_sha256: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as work:
            download = Path(work) / path.name
            with urlopen(url, timeout=120) as source, download.open("wb") as target:
                copyfileobj(source, target)
            if _file_hash(download) != expected_sha256:
                raise ValueError(f"Downloaded {path.name} outside its pinned SHA-256")
            download.replace(path)
    if _file_hash(path) != expected_sha256:
        raise ValueError(f"{path.name} differs from its pinned SHA-256")
    return path


def _load_sob(input_dir: Path) -> tuple[list[dict], list[dict]]:
    evaluation, candidates = [], []
    for name, (hub_file, count, digest) in SOB_FILES.items():
        url = f"https://huggingface.co/datasets/interfaze-ai/sob/resolve/{SOB_REVISION}/{hub_file}-00000-of-00001.parquet"
        path = _verified_file(input_dir / f"{name}.parquet", url, digest)
        is_evaluation = name in ("data-test", "image-train", "audio-train")
        source_column = {"image-train": "source_pdf", "audio-train": "meeting_id"}.get(name, "source_id")
        columns = ["record_id", source_column, "context", "question"]
        if not is_evaluation:
            columns += ["schema_complexity", "json_schema", "ground_truth"]
        records = pq.read_table(path, columns=columns).to_pylist()
        if len(records) != count:
            raise ValueError(f"{name} must have {count} rows")
        for index, row in enumerate(records):
            if source_column != "source_id":
                row["source_id"] = row.pop(source_column)
            if not row["source_id"] or not row["record_id"] or not row["context"]:
                raise ValueError(f"{name} row {index} has incomplete provenance")
            row.update(modality={"image-train": "image", "audio-train": "audio"}.get(name, "text"))
            row.update(split=name, row_index=index)
        (evaluation if is_evaluation else candidates).extend(records)
    return evaluation, candidates


def _canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _valid_gold(row: dict) -> bool:
    schema = json.loads(row["json_schema"])
    gold = json.loads(row["ground_truth"])
    return isinstance(gold, dict) and Draft7Validator(schema).is_valid(gold)


def sob_messages(row: dict) -> list[dict]:
    """Return the official SOB prompt and the release's exact gold object."""
    schema = json.dumps(json.loads(row["json_schema"]), indent=2)
    user = f"Context:\n{row['context']}\n\nQuestion: {row['question']}\n\nRespond with JSON matching this schema:\n{schema}"
    return [
        {"role": "system", "content": SOB_SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": _canonical_json(json.loads(row["ground_truth"]))},
    ]


def _sort_key(row: dict, seed: int) -> str:
    return _sha256(f"{seed}:{row['record_id']}")


def _choose_text_dev(rows: list[dict]) -> list[dict]:
    by_source = {}
    for row in sorted(rows, key=lambda item: _sort_key(item, DEV_SEED)):
        by_source.setdefault(row["source_id"], row)
        if len(by_source) == TEXT_DEV_ROWS:
            break
    if len(by_source) != TEXT_DEV_ROWS:
        raise ValueError("Too few eligible independent text sources for development")
    return list(by_source.values())


def _object_schema(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _procedural_dev() -> list[dict]:
    rows = []
    rng = random.Random(DEV_SEED)
    strings = {"type": "string"}
    integers = {"type": "integer"}
    for index in range(PROCEDURAL_DEV_ROWS):
        label = rng.choice(("Cinder", "Quill", "Aspen", "Mica", "Sable", "Iris", "Linden", "Rill"))
        shipment = f"{label}-Q{rng.randrange(1000, 9999)}"
        place = rng.choice(("Alder", "Hollow", "Juniper", "Boulder", "Willow", "Meadow"))
        requested, accepted = rng.randrange(450, 1600), rng.randrange(120, 450)
        document_id = f"ocr-{DEV_SEED}-{index:03d}"
        document = {
            "context": (
                f"RIDGE CO-OPERATIVE  /  RECEIVING MEMO {document_id}\n"
                "OCR capture  1 / 2   values are individual units\n"
                "LOTS     SHELF        EXPECTED          COUNTED\n"
                f"{shipment}    {place}       {requested}            {accepted}\n"
                f"retired-01   Cedar        {accepted}            18\n"
                "The retired row is archived. Confirm only the active lot on this memo.\n"
                "OCR capture  2 / 2   Disposition on active lot: Recount Requested."
            ),
            "question": "Extract the active lot, shelf, expected and counted units, and current disposition.",
            "json_schema": _object_schema(
                {
                    "lot": strings,
                    "shelf": strings,
                    "units": _object_schema({"expected": integers, "counted": integers}),
                    "status": strings,
                }
            ),
            "ground_truth": {
                "lot": shipment,
                "shelf": place,
                "units": {"expected": requested, "counted": accepted},
                "status": "Recount Requested",
            },
        }
        weekday = rng.choice(("Wednesday", "Thursday", "Friday", "Monday"))
        owner = rng.choice(("Ira", "Perry", "Sana", "Tess", "Val", "Nora"))
        meeting_id = f"meeting-{DEV_SEED}-{index:03d}"
        meeting = {
            "context": (
                f"Meeting log {meeting_id} / procurement desk\n"
                f"[00:00] Lee: The draft ticket for {shipment} says we were going to send it to storage.\n"
                "[00:06] Mina: Storage was the old plan. It is staying at the receiving counter.\n"
                f"[00:15] {owner}: I will recount the units on {weekday}.\n"
                f"[00:21] Lee: Agreed. Record the status as Recount Requested and list {owner} as the owner.\n"
                "[00:30] Mina: Do not carry storage forward into this decision."
            ),
            "question": "Extract the current lot, location and status, plus the recount owner and day.",
            "json_schema": _object_schema(
                {
                    "lot": strings,
                    "location": strings,
                    "status": strings,
                    "recount": _object_schema({"owner": strings, "day": strings}),
                }
            ),
            "ground_truth": {
                "lot": shipment,
                "location": "receiving counter",
                "status": "Recount Requested",
                "recount": {"owner": owner, "day": weekday},
            },
        }
        for modality, row, source_id in (("image", document, document_id), ("audio", meeting, meeting_id)):
            row.update(
                modality=modality,
                source_id=source_id,
                record_id=_sha256(source_id),
                schema_complexity="medium",
                split="procedural-dev",
                row_index=index,
            )
            row["json_schema"] = _canonical_json(row["json_schema"])
            row["ground_truth"] = _canonical_json(row["ground_truth"])
            rows.append(row)
    return rows


def _load_general_chat(path: Path, guards: tuple[SplitGuard, ...]) -> list[dict]:
    candidates = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            prompt = json.loads(line)["prompt"]
            request = prompt["text"].strip()
            if (
                prompt["role"] != "prompter"
                or prompt["lang"] != "en"
                or prompt.get("synthetic")
                or not 12 <= len(request) <= 500
                or "<|" in request
            ):
                continue
            replies = [
                (reply["rank"], reply["message_id"], reply["text"].strip())
                for reply in prompt.get("replies", ())
                if reply["role"] == "assistant"
                and reply["lang"] == "en"
                and not reply.get("synthetic")
                and isinstance(reply.get("rank"), int)
                and 20 <= len(reply["text"].strip()) <= 1300
                and "<|" not in reply["text"]
            ]
            if not replies:
                continue
            _, reply_id, response = min(replies)
            row = {
                "record_id": reply_id,
                "source_id": prompt["message_id"],
                "modality": "general",
                "split": "oasst-ready",
                "context": request + "\n" + response,
                "question": request,
                "response": response,
            }
            key = _text_hash(request)
            if key in candidates or any(guard.overlap(row) for guard in guards):
                continue
            candidates[key] = row
    return list(candidates.values())


def _load_tokenizer(source: Path) -> PreTrainedTokenizerFast:
    files = {
        name: _verified_file(
            source / name,
            f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{MINI_REVISION}/{remote}",
            digest,
        )
        for name, (remote, digest) in TOKENIZER_FILES.items()
    }
    return PreTrainedTokenizerFast(
        tokenizer_file=str(files["tokenizer.json"]),
        chat_template=files["mini-chat-template.jinja"].read_text(encoding="utf-8"),
        eos_token="<|content_model_end_sampling|>",
        pad_token="<|endoftext|>",
    )


def _training_rows(rows: list[dict], tokenizer: PreTrainedTokenizerFast, max_tokens: int) -> tuple[list[dict], int]:
    rendered_rows, too_long = [], 0
    for start in range(0, len(rows), 128):
        batch = rows[start : start + 128]
        messages = [
            sob_messages(row)
            if row["modality"] == "text"
            else [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["response"]},
            ]
            for row in batch
        ]
        effort = "none" if batch[0]["modality"] == "text" else "low"
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort=effort)
        lengths = tokenizer(rendered, add_special_tokens=False, return_length=True)["length"]
        for row, conversation, text, length in zip(batch, messages, rendered, lengths, strict=True):
            if (
                text.count(NATIVE_OPEN) != 1
                or "<|content_thinking|>" in text
                or not text.endswith(NATIVE_OPEN + conversation[-1]["content"] + NATIVE_CLOSE)
            ):
                raise ValueError(f"Unexpected native template output for {row['record_id']}")
            if length > max_tokens:
                too_long += 1
                continue
            rendered_rows.append(
                {
                    "record_id": row["record_id"],
                    "source_id": row["source_id"],
                    "source_split": row["split"],
                    "source_row": row.get("row_index"),
                    "modality": row["modality"],
                    "messages": json.dumps(conversation, ensure_ascii=False, separators=(",", ":")),
                    "tools": "[]",
                    "reasoning_effort": effort,
                    "rendered_tokens": length,
                    "context_sha256": _text_hash(row["context"]),
                    "question_sha256": _text_hash(row["question"]),
                }
            )
    return rendered_rows, too_long


def _write_jsonl(path: Path, records: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(_canonical_json(row) + "\n")
    return _file_hash(path)


def _split_hash(rows: list[dict], keys: tuple[str, ...]) -> str:
    return _sha256(_canonical_json(sorted(tuple(row[key] for key in keys) for row in rows)))


def _load_general_eval(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        items = json.load(source)
    if Counter(item["kind"] for item in items) != {"mmlu": 300, "math": 50}:
        raise ValueError("General eval exclusions require 300 MMLU and 50 math prompts")
    rows = []
    for item in items:
        prompt = item["prompt"]
        question = prompt.split("\n\nA.", maxsplit=1)[0].removesuffix(" Respond with just the integer.")
        rows.append({"question": question, "context": prompt})
    for row in rows:
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError("General eval exclusions must supply a nonempty question in every row")
    return rows


def _reject_overlaps(rows: list[dict], guard: SplitGuard, counts: Counter) -> list[dict]:
    eligible = []
    for row in rows:
        reason = guard.overlap(row)
        if reason:
            counts[reason] += 1
        else:
            eligible.append(row)
    return eligible


def _select_budget(pool: list[dict], max_rows: int | None, token_budget: int | None) -> list[dict]:
    selected, tokens = [], 0
    for row in sorted(pool, key=lambda item: _sort_key(item, TRAIN_SEED)):
        if max_rows is not None and len(selected) == max_rows:
            break
        if token_budget is None or tokens + row["rendered_tokens"] <= token_budget:
            tokens += row["rendered_tokens"]
            selected.append(row)
    if not selected:
        raise ValueError("The training budget selected no SOB rows")
    return selected


def _prepare_sources(arguments: argparse.Namespace) -> tuple[list[dict], list[dict], dict, tuple[SplitGuard, ...]]:
    evaluation, candidates = _load_sob(arguments.sob_dir)
    eval_guard = SplitGuard.from_rows(evaluation)
    raw_eval_contexts = {row["context"] for row in evaluation}
    exact_gate9a = sum(
        row["record_id"] in eval_guard.record_ids
        or row["source_id"] in eval_guard.source_ids
        or row["context"] in raw_eval_contexts
        for row in candidates
    )
    if exact_gate9a != 379:
        raise RuntimeError(f"The pinned Gate 9a quarantine has 379 rows, found {exact_gate9a}")
    eval_rejects, dev_rejects, general_rejects = Counter(), Counter(), Counter()
    pool = _reject_overlaps(candidates, eval_guard, eval_rejects)
    general_eval = _load_general_eval(arguments.general_eval)
    general_guard = SplitGuard.from_rows(general_eval)
    pool = _reject_overlaps(pool, general_guard, general_rejects)
    unique = {}
    invalid_gold = 0
    for row in pool:
        if row["record_id"] not in unique:
            if _valid_gold(row) and "<|" not in (row["context"] + row["question"] + row["ground_truth"]):
                unique[row["record_id"]] = row
            else:
                invalid_gold += 1
    dev = _choose_text_dev(list(unique.values())) + _procedural_dev()
    if any(eval_guard.overlap(row) or general_guard.overlap(row) or not _valid_gold(row) for row in dev):
        raise RuntimeError("Development contains an evaluation overlap or an invalid gold object")
    dev_guard = SplitGuard.from_rows(dev)
    pool = _reject_overlaps(list(unique.values()), dev_guard, dev_rejects)
    proof = {
        "sob_release": SOB_REVISION,
        "sob_scorer": SCORER_REVISION,
        "mini_model_revision": MINI_REVISION,
        "train_seed": TRAIN_SEED,
        "dev_seed": DEV_SEED,
        "input_files": {name + ".parquet": digest for name, (_, _, digest) in SOB_FILES.items()},
        "official_eval": dict(Counter(row["modality"] for row in evaluation)),
        "released_corpus_rows": len(candidates),
        "gate9a_exact_quarantined": exact_gate9a,
        "official_eval_exclusions": dict(eval_rejects),
        "general_eval_exclusions": dict(general_rejects),
        "general_eval_questions": len(general_eval),
        "general_eval_exclusions_file_sha256": _file_hash(arguments.general_eval),
        "duplicate_candidate_record_rows_removed": (
            len(candidates) - sum(eval_rejects.values()) - sum(general_rejects.values()) - invalid_gold - len(unique)
        ),
        "invalid_gold_or_reserved_marker_rows_removed": invalid_gold,
        "train_candidates_removed_for_dev_overlap": dict(dev_rejects),
        "dev_counts": dict(Counter(row["modality"] for row in dev)),
        "official_eval_membership_sha256": _split_hash(evaluation, ("split", "row_index", "record_id")),
        "dev_membership_sha256": _split_hash(dev, ("split", "row_index", "record_id")),
        "near_duplicate_rule": {
            "normalization": "Unicode NFKC, case-fold and Unicode word segmentation",
            "shingle_size_words": SHINGLE_WIDTH,
            "min_distinct_shingles": MIN_SHINGLES,
            "containment_fraction_of_shorter_set": [NEAR_NUMERATOR, NEAR_DENOMINATOR],
            "comparison": "exact shingle intersection after exhaustive shorter-set prefix filtering",
        },
        "licences": {
            "SOB release and scorer": ["MIT", "https://github.com/InterfazeAI/sob/blob/main/LICENSE"],
            "HotpotQA source": ["CC BY-SA 4.0", "https://hotpotqa.github.io/"],
            "olmOCR-bench evaluation source": [
                "ODC-BY 1.0, database rights",
                "https://huggingface.co/datasets/allenai/olmOCR-bench#license",
            ],
            "AMI evaluation source": ["CC BY 4.0", "https://groups.inf.ed.ac.uk/ami/corpus/license.shtml"],
            "OpenAssistant/oasst1 general chat": [
                "Apache-2.0",
                f"https://huggingface.co/datasets/OpenAssistant/oasst1/blob/{OASST_REVISION}/LICENSE",
            ],
            "Procedural development examples": ["Original, generated by this checkout from fictional records"],
        },
    }
    return pool, dev, proof, (eval_guard, dev_guard, general_guard)


def build_training_data(arguments: argparse.Namespace) -> dict:
    """Verify the release, build a frozen development split, and write the guarded SFT mix."""
    pool, dev, proof, guards = _prepare_sources(arguments)
    print(f"Verified official membership and reserved {len(dev)} development rows.", flush=True)
    tokenizer = _load_tokenizer(arguments.cache_dir)
    rendered_pool, too_long = _training_rows(pool, tokenizer, arguments.max_row_tokens)
    selected = _select_budget(rendered_pool, arguments.max_sob_rows, arguments.sob_token_budget)
    general_count = (len(selected) * 15 + 42) // 85
    archive = _verified_file(
        arguments.cache_dir / "oasst.jsonl.gz",
        f"https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/{OASST_REVISION}/{OASST_ARCHIVE}",
        OASST_SHA256,
    )
    general_sources = _load_general_chat(archive, guards)
    general_pool, _ = _training_rows(general_sources, tokenizer, arguments.max_row_tokens)
    if len(general_pool) < general_count:
        raise ValueError(f"Eligible general chat has {len(general_pool)} rows, requested {general_count}")
    general = sorted(general_pool, key=lambda row: _sort_key(row, TRAIN_SEED))[:general_count]
    combined = sorted(selected + general, key=lambda row: _sort_key(row, TRAIN_SEED + 1))

    original_by_id = {row["record_id"]: row for row in pool + general_sources}
    kept_sources = [original_by_id[row["record_id"]] for row in rendered_pool + general]
    checks = {
        name: sum(guard.overlap(row) is not None for row in kept_sources)
        for name, guard in zip(("official_eval", "development", "general_eval"), guards, strict=True)
    }
    if any(checks.values()):
        raise RuntimeError(f"Found forbidden overlap in verified pool: {checks}")
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        proof.update(
            official_eval_overlap=checks["official_eval"],
            development_overlap=checks["development"],
            general_eval_overlap=checks["general_eval"],
            max_row_tokens=arguments.max_row_tokens,
            sob_token_budget=arguments.sob_token_budget,
            sob_candidates_over_length=too_long,
            sob_eligible_unmixed_pool=len(rendered_pool),
            sob_selected_training_rows=len(selected),
            sob_selected_training_tokens=sum(row["rendered_tokens"] for row in selected),
            general_source_revision=OASST_REVISION,
            general_source_archive_sha256=OASST_SHA256,
            general_selected_training_rows=len(general),
            general_fraction=len(general) / len(combined),
            training_rows=len(combined),
            training_tokens=sum(row["rendered_tokens"] for row in combined),
            train_pool_sha256=_write_jsonl(work / "train-pool.jsonl", rendered_pool),
            train_sha256=_write_jsonl(work / "train.jsonl", combined),
            dev_sha256=_write_jsonl(work / "dev.jsonl", dev),
            train_membership_sha256=_split_hash(combined, ("source_split", "record_id", "context_sha256")),
        )
        (work / "proof.json").write_text(json.dumps(proof, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        for name in ("train-pool.jsonl", "train.jsonl", "dev.jsonl", "proof.json"):
            (work / name).replace(output / name)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sob-dir", type=Path, help="Directory holding the pinned release Parquet files")
    parser.add_argument("--cache-dir", type=Path, help="Directory holding pinned Mini tokenizer and general archive")
    parser.add_argument(
        "--general-eval", type=Path, required=True, help="Frozen MMLU and math prompts in a JSON array"
    )
    parser.add_argument("--max-row-tokens", type=int, default=4096)
    parser.add_argument("--max-sob-rows", type=int)
    parser.add_argument("--sob-token-budget", type=int)
    arguments = parser.parse_args()
    arguments.cache_dir = arguments.cache_dir or arguments.output / "source"
    arguments.sob_dir = arguments.sob_dir or arguments.output / "source"
    if any(
        value is not None and value < 1
        for value in (arguments.max_row_tokens, arguments.max_sob_rows, arguments.sob_token_budget)
    ):
        parser.error("Training token and row budgets must be positive")
    print(json.dumps(build_training_data(arguments), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
