"""Fixed MMLU, arithmetic and next-token probes for the Mini pass-count gate."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, TypedDict

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_SEED = 4782
MATH_SEED = 204091
MC_COUNT = 300
MATH_COUNT = 150
AGREEMENT_COUNT = 200
CHOICE_LABELS = "ABCD"
ASSISTANT_TEXT = "<|message_model|><|content_text|>"
FINAL_INTEGER = re.compile(r"(?:Answer:\s*)?([+-]?[0-9]+)\.?\s*", re.IGNORECASE)


@dataclass(frozen=True)
class QualityWorkload:
    multiple_choice: tuple[tuple[str, int], ...]
    math: tuple[tuple[str, int], ...]
    agreement: tuple[str, ...]


class QualityScores(TypedDict):
    mc_correct: int
    mc_total: int
    math_correct: int
    math_total: int
    next_tokens: list[int]


def build_math_problems(seed: int = MATH_SEED, problem_count: int = MATH_COUNT) -> tuple[tuple[str, int], ...]:
    """Generate distinct integer-answer problems from six arithmetic templates."""
    rng = random.Random(seed)
    problems = []
    for index, count in enumerate(rng.sample(range(30, 600), problem_count)):
        multiplier, offset = rng.randint(3, 12), rng.randint(2, 25)
        match index % 6:
            case 0:
                question = (
                    f"A studio has {count} blank postcards. It orders {multiplier} packets of {offset}, "
                    f"then uses {offset} postcards for a workshop. How many blank postcards are left?"
                )
                answer = count + (multiplier - 1) * offset
            case 1:
                question = (
                    f"A store has {count * 4} ceramic tiles. It sets aside one quarter for repairs "
                    f"and sells {offset} of the remaining tiles. How many tiles are left for sale?"
                )
                answer = count * 3 - offset
            case 2:
                question = (
                    f"A kitchen bakes {multiplier} trays of {count} crackers. "
                    f"It packs the crackers into bags holding {multiplier} crackers each and gives away {offset} bags. "
                    f"How many full bags are left?"
                )
                answer = count - offset
            case 3:
                question = (
                    f"A pump moves {count * 2} liters of water per hour. It runs for {multiplier} hours "
                    f"and then for another 30 minutes. How many liters does it move altogether?"
                )
                answer = count * (2 * multiplier + 1)
            case 4:
                question = (
                    f"A craft club has {count} dollars. It receives {offset} dollars from each of {multiplier} donors "
                    f"and spends {offset * 2} dollars on paint. How many dollars remain?"
                )
                answer = count + offset * (multiplier - 2)
            case _:
                question = (
                    f"A gardener adds {count} centimeters of tubing to a {multiplier}-meter length. "
                    f"She cuts off {offset} centimeters. How many centimeters of tubing remain?"
                )
                answer = 100 * multiplier + count - offset
        problems.append((question + " Respond with just the integer.", answer))
    return tuple(problems)


def load_quality_workload(*, reduced: bool = False) -> QualityWorkload:
    """Select disjoint MMLU test questions and build the fixed math workload."""
    parquet = hf_hub_download(
        "cais/mmlu",
        "all/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=MMLU_REVISION,
        token=False,
    )
    dataset = load_dataset("parquet", data_files={"test": parquet}, split="test")
    agreement_count = 100 if reduced else AGREEMENT_COUNT
    rng = random.Random(MMLU_SEED)
    seen = set()
    selection = []
    for index in rng.sample(range(len(dataset)), len(dataset)):
        row = dataset[index]
        question = " ".join(row["question"].split()).casefold()
        if question in seen:
            continue
        seen.add(question)
        selection.append(row)
        if len(selection) == MC_COUNT + agreement_count:
            break
    if len(selection) != MC_COUNT + agreement_count:
        raise ValueError("MMLU test set has too few distinct questions for both probes.")

    multiple_choice = []
    for row in selection[:MC_COUNT]:
        options = "\n".join(f"{label}. {choice}" for label, choice in zip(CHOICE_LABELS, row["choices"], strict=True))
        prompt = f"{row['question']}\n\n{options}\n\nRespond with just the letter of the correct option."
        multiple_choice.append((prompt, row["answer"]))
    agreement = tuple(f"{row['question']}\n\nGive a short answer." for row in selection[MC_COUNT:])
    return QualityWorkload(
        multiple_choice=tuple(multiple_choice),
        math=build_math_problems(problem_count=50 if reduced else MATH_COUNT),
        agreement=agreement,
    )


def _render_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
    )


def _encode_batch(tokenizer: PreTrainedTokenizerBase, prompts: list[str], device):
    return tokenizer(prompts, add_special_tokens=False, padding=True, padding_side="left", return_tensors="pt").to(
        device
    )


def _choice_token_ids(tokenizer: PreTrainedTokenizerBase, rendered_prompt: str) -> list[int]:
    prefix = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    labels = []
    for label in CHOICE_LABELS:
        appended = tokenizer.encode(rendered_prompt + label, add_special_tokens=False)
        if appended[:-1] != prefix:
            raise ValueError(f"The choice {label} is not one token after the assistant text marker.")
        labels.append(appended[-1])
    if len(set(labels)) != len(CHOICE_LABELS):
        raise ValueError("Multiple-choice labels map to repeated token IDs.")
    return labels


def _parse_answer(text: str) -> int | None:
    _, marker, final = text.rpartition("<|content_text|>")
    if not marker and "<|content_thinking|>" in text:
        return None
    content = final if marker else text
    content = content.removeprefix("<|message_model|>").split("<|", maxsplit=1)[0]
    match = FINAL_INTEGER.fullmatch(content.strip())
    return int(match[1]) if match else None


def _score_multiple_choice(model, tokenizer, examples, batch_size: int) -> int:
    score = 0
    for batch in batched(examples, batch_size):
        prompts = [_render_prompt(tokenizer, prompt) + ASSISTANT_TEXT for prompt, _ in batch]
        labels = torch.tensor([_choice_token_ids(tokenizer, prompt) for prompt in prompts], device=model.device)
        tokens = _encode_batch(tokenizer, prompts, model.device)
        logits = model(**tokens, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        choice_scores = logits.log_softmax(dim=-1).gather(1, labels)
        targets = torch.tensor([answer for _, answer in batch], device=model.device)
        score += int((choice_scores.argmax(dim=1) == targets).sum().item())
    return score


def math_completions(model, tokenizer, problems, batch_size: int, max_new_tokens: int):
    """Yield each fixed problem, its decoded response, and the generated token IDs."""
    for batch in batched(problems, batch_size):
        prompts = [_render_prompt(tokenizer, prompt) for prompt, _ in batch]
        tokens = _encode_batch(tokenizer, prompts, model.device)
        result = model.generate(
            **tokens,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated = result[:, tokens.input_ids.size(1) :].tolist()
        completions = tokenizer.batch_decode(generated, skip_special_tokens=False)
        yield from zip(batch, completions, generated, strict=True)


def _score_math(model, tokenizer, problems, batch_size: int, max_new_tokens: int) -> int:
    return sum(
        _parse_answer(text) == target
        for (_, target), text, _ in math_completions(model, tokenizer, problems, batch_size, max_new_tokens)
    )


def _predict_next_tokens(model, tokenizer, prompts, batch_size: int) -> list[int]:
    predictions = []
    for batch in batched(prompts, batch_size):
        rendered = [_render_prompt(tokenizer, prompt) + ASSISTANT_TEXT for prompt in batch]
        tokens = _encode_batch(tokenizer, rendered, model.device)
        logits = model(**tokens, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        predictions.extend(logits.argmax(dim=-1).tolist())
    return predictions


@torch.inference_mode()
def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    workload: QualityWorkload,
    *,
    batch_size: int = 8,
    math_max_new_tokens: int = 256,
) -> QualityScores:
    """Return exact counts and top-1 token IDs for the same untrained model checkpoint."""
    if model.training or tokenizer.pad_token_id is None or batch_size < 1:
        raise ValueError("Evaluation requires model.eval(), a tokenizer pad token and a positive batch size.")
    return {
        "mc_correct": _score_multiple_choice(model, tokenizer, workload.multiple_choice, batch_size),
        "mc_total": len(workload.multiple_choice),
        "math_correct": _score_math(model, tokenizer, workload.math, batch_size, math_max_new_tokens),
        "math_total": len(workload.math),
        "next_tokens": _predict_next_tokens(model, tokenizer, workload.agreement, batch_size),
    }


def next_token_matches(scores: QualityScores, stock_scores: QualityScores) -> int:
    """Count top-1 matches on the shared agreement prompts."""
    return sum(left == right for left, right in zip(scores["next_tokens"], stock_scores["next_tokens"], strict=True))
