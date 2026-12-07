"""Bake exact native completion labels for single-turn Mini conversations."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from datasets import Dataset, DatasetDict

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.pipeline.coordinated_map import coordinated_pack, resolve_map_num_proc
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.paths import METADATA_FILE
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

ASSISTANT = "<|message_model|>"
THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
CALL = "<|content_invoke_tool_json|>"
END = "<|end_message|>"
EOS = "<|content_model_end_sampling|>"
NATIVE_MARKERS = (ASSISTANT, THINKING, TEXT, CALL, END, EOS)


def _expected_response_blocks(row: dict[str, str], conversation_field: str) -> list[str]:
    messages = json.loads(row[conversation_field])
    if [message["role"] for message in messages] not in (["user", "assistant"], ["system", "user", "assistant"]):
        raise ValueError("A Mini replay row must contain one user and one final assistant, with an optional system.")
    assistant = messages[-1]
    reasoning = assistant.get("reasoning_content", "")
    content = assistant.get("content", "")
    calls = assistant.get("tool_calls", [])
    if not isinstance(reasoning, str) or not isinstance(content, str) or not isinstance(calls, list) or len(calls) > 1:
        raise ValueError("Mini replay expects reasoning and content strings and at most one tool call.")
    if reasoning and not reasoning.strip():
        raise ValueError("A Mini replay thinking block must contain more than whitespace.")
    if not content.strip() and not calls:
        raise ValueError("A Mini replay row must include a final answer or a tool call.")
    blocks = [THINKING] if reasoning else []
    if content:
        blocks.append(TEXT)
    if calls:
        blocks.append(CALL)
    return blocks


def _label_row(
    row: dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    marker_ids: dict[str, int],
    eos_token_ids: frozenset[int],
) -> tuple[list[int], list[int], int]:
    blocks = _expected_response_blocks(row, config.conversation_field)
    ids = tokenize_training_row(
        row,
        tokenizer,
        eos_token_ids,
        conversation_field=config.conversation_field,
        system_prompt=config.system_prompt,
        model_supports_system_role=config.model_supports_system_role,
        interleaved_thinking=config.interleaved_thinking,
        tools_field=config.tools_field,
        reasoning_effort_field=config.reasoning_effort_field,
    )["input_ids"]
    if len(ids) > config.max_length:
        raise ValueError(f"Native Mini replay row has {len(ids)} tokens and exceeds max_length={config.max_length}.")
    starts = [index for index, token in enumerate(ids) if token == marker_ids[ASSISTANT]]
    if len(starts) != len(blocks) or not starts[0] or ids[-1] != marker_ids[EOS] or ids.count(marker_ids[EOS]) != 1:
        raise ValueError("The native Mini replay row must render its expected assistant blocks then one sampling EOS.")

    reasoning_tokens = 0
    block_markers = {marker_ids[name] for name in (THINKING, TEXT, CALL)}
    for start, stop, name in zip(starts, [*starts[1:], len(ids) - 1], blocks, strict=True):
        block = ids[start:stop]
        content_tokens = [token for token in block if token in block_markers]
        content_marker = marker_ids[name]
        if content_tokens != [content_marker] or block[-1] != marker_ids[END] or block.count(marker_ids[END]) != 1:
            raise ValueError(f"The rendered {name} block is missing its native content or closing marker.")
        content_length = len(block) - block.index(content_marker) - 2
        if content_length < 1:
            raise ValueError(f"The rendered {name} block has no content tokens.")
        if name == THINKING:
            reasoning_tokens = content_length

    first = starts[0]
    return ids, [LABEL_IGNORE_INDEX] * first + ids[first:], reasoning_tokens


def bake_training_rows(
    rows: Iterable[dict[str, str]],
    destination: Path,
    *,
    tokenizer: PreTrainedTokenizerBase,
    config: PreprocessingConfig,
    eos_token_ids: frozenset[int],
) -> dict[str, int]:
    """Write a packed Halo dataset with exact native assistant labels and return its counts."""
    if (
        config.mode != "chat"
        or config.is_vlm
        or not config.pack_sequences
        or config.packing_strategy != "bfd"
        or config.num_shards != 1
        or not config.train_on_completions_only
        or config.assistant_message_template != ASSISTANT
    ):
        raise ValueError("Use unsharded BFD-packed chat completion training with Mini's native assistant marker.")
    marker_ids = dict(zip(NATIVE_MARKERS, tokenizer.convert_tokens_to_ids(list(NATIVE_MARKERS)), strict=True))
    if tokenizer.convert_ids_to_tokens(list(marker_ids.values())) != list(NATIVE_MARKERS):
        raise ValueError("The tokenizer must carry Mini's native assistant, content, and stop tokens.")
    if eos_token_ids != {marker_ids[EOS]} or config.eos_token is not None:
        raise ValueError("Keep Mini's stock sampling EOS for replay training and generation.")
    if destination.exists():
        raise FileExistsError(destination)

    source = {"input_ids": [], "labels": []}
    stats = {"reasoning_rows": 0, "reasoning_tokens": 0, "row_tokens": 0, "supervised_tokens": 0, "max_row_tokens": 0}
    for row in rows:
        ids, labels, reasoning_tokens = _label_row(row, tokenizer, config, marker_ids, eos_token_ids)
        source["input_ids"].append(ids)
        source["labels"].append(labels)
        stats["reasoning_rows"] += bool(reasoning_tokens)
        stats["reasoning_tokens"] += reasoning_tokens
        stats["row_tokens"] += len(ids)
        stats["supervised_tokens"] += len(labels) - labels.count(LABEL_IGNORE_INDEX)
        stats["max_row_tokens"] = max(stats["max_row_tokens"], len(ids))

    if not source["input_ids"]:
        raise ValueError("Provide at least one Mini replay row.")
    packed = coordinated_pack(
        Dataset.from_dict(source),
        seq_length=config.max_length,
        strategy=config.packing_strategy,
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    if sum(len(ids) for ids in packed["input_ids"]) != stats["row_tokens"]:
        raise RuntimeError("Packing changed the number of tokens in the Mini replay dataset.")
    if (
        sum(len(labels) - labels.count(LABEL_IGNORE_INDEX) for labels in packed["labels"])
        != stats["supervised_tokens"]
    ):
        raise RuntimeError("Packing changed the number of supervised Mini replay tokens.")
    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=tokenizer.chat_template,
        eos_token_ids=sorted(eos_token_ids),
        final_turn_closer_ids=resolve_final_turn_closers(tokenizer, eos_token_ids),
        max_length=config.max_length,
        packed=True,
        packing_strategy=config.packing_strategy,
        train_on_completions_only=True,
        total_train_examples=len(packed),
        config=asdict(config),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gate3b-bake-", dir=destination.parent) as directory:
        artifact = Path(directory) / "data"
        DatasetDict({"train": packed}).save_to_disk(str(artifact))
        write_stamped_sidecar(str(artifact / METADATA_FILE), metadata)
        artifact.rename(destination)
    return {**stats, "training_rows": len(source["input_ids"]), "packed_rows": len(packed)}
