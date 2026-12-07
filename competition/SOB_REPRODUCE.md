# Reproduce the Inkling Mini SOB run

From the checkout root in the Halo Hopper 1.3.0 image, use a writable directory outside the checkout. The command downloads the frozen public training rows and proof, checks their hashes, and uses Halo's native bake and SFT entry points. Pass `--dataset-dir` to use a local copy of the dataset. Pass `--prepare-only` to bake without GPU training.

```bash
python scripts/competition/sob_reproduce_training.py --work-dir /tmp/halo-sob-train
```

The output under `sft` includes steps 37, 74, 111 and 148. Evaluate `sft/checkpoint-74`, which comes from the original 148-step learning-rate schedule. The wrapper and YAML are the same ones that produced the submitted adapter. The [manifest's evaluation command](submission.yaml) accepts `--adapter /tmp/halo-sob-train/sft/checkpoint-74` when the rerun reproduces the submitted adapter bytes. Use the frozen dev sets with `scripts/competition/sob_mode_dev_vllm.py` to compare independently retrained adapters.

The manifest's `run.command` also works on the recorded base checkout. It fetches a checksummed archive containing the same baked data and recipe, resolves its working paths in a fresh temporary directory, and invokes the upstream SFT entry point. Append `--dry-run` to inspect its resolved command without training. Set `SOB_TRAIN_ARCHIVE` to the staged `prepared.tar.gz` to test before the dataset is public.

## Score stock and checkpoint 74

Run the following from the checkout root in the pinned inference image below, with PyArrow 26.0.1, NumPy and jsonschema available. It downloads the pinned base, benchmark and official scorer anonymously. It checks the adapter hashes, folds the LoRA weights for serving, and scores both models separately for seeds `902027`, `902028` and `902029`. Apply `--limit-per-split 2` for a six-item smoke or `--dry-run` for a CPU plan. Results and confidence intervals are written under `--work-dir`.

```bash
python3 scripts/competition/sob_submission_eval.py \
  --adapter achu-mohith/inkling-mini-sob-checkpoint-74 --work-dir /tmp/halo-sob-score
```

For the locked general probes, `sob_general_freeze.py` creates the pinned MMLU and math rows. Call `run_general_probe` in `scripts/competition/sob_general_vllm.py` with the loaded stock or folded engine and the frozen rows. The probe verifies the workload digest. Evaluation uses high effort with greedy decoding and a 2,048-token cap.

## Rebuild the mix from source

The data builder downloads pinned SOB Parquet, OpenAssistant and Inkling tokenizer files without credentials. The general eval builder downloads its pinned MMLU data. The mix builder consumes the frozen teacher responses separately.

```bash
work=${SOB_WORK_DIR:-/tmp/halo-sob-source}
mkdir -p "$work"
python scripts/competition/sob_general_freeze.py --output "$work/general.json"
python scripts/competition/sob_training_data.py --output "$work/inherited" \
  --sob-dir "$work/sob" --general-eval "$work/general.json" --max-sob-rows 3000
python -m scripts.competition.sob_mode_data prepare --general-probe "$work/general.json" \
  --sob-input-dir "$work/sob" --sob-dev "$work/inherited/dev.jsonl" \
  --sob-proof "$work/inherited/proof.json" --output "$work/prepared"
```

Run the teacher with the same work directory mounted in the pinned Inkling-enabled vLLM image on a B200. The image is `vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc`.

```bash
work=${SOB_WORK_DIR:-/tmp/halo-sob-source}
for file in sob/common/prompts.py sob/common/serialization.py utils/utils.py; do
  mkdir -p "$(dirname "$work/scorer/$file")"
  curl --disable -fLsS "https://raw.githubusercontent.com/InterfazeAI/sob/da785a8521c8954283b2989d01e54d80c4e023c6/$file" \
    -o "$work/scorer/$file"
done
base=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("thinkingmachines/Inkling-2-Mini", revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", token=False))')
PYTHONPATH="$work/scorer${PYTHONPATH:+:$PYTHONPATH}" \
  python3 scripts/competition/sob_mode_teacher.py --stock-checkpoint "$base" \
  --prompts "$work/prepared/teacher-prompts.json" --proof "$work/prepared/prompt-proof.json" \
  --output "$work/teacher.jsonl"
```

With the same pinned tokenizer available in the Halo image, validate the teacher replays and assemble the new mix. The dataset's frozen train hash is `800f160cdd86f3f672545d209691e8f96b4aacf529f855ff1b27eee7624b7d9e`. Reproducing the measured run uses the published bytes checked by the training wrapper.

```bash
work=${SOB_WORK_DIR:-/tmp/halo-sob-source}
base=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("thinkingmachines/Inkling-2-Mini", revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", token=False, ignore_patterns=["*.safetensors"]))')
python -m scripts.competition.sob_mode_data mix --prepared "$work/prepared" \
  --teacher "$work/teacher.jsonl" --sob-train "$work/inherited/train.jsonl" \
  --sob-proof "$work/inherited/proof.json" --tokenizer-dir "$base" --output "$work/mix"
sha256sum "$work/mix/train.jsonl"
```

The archived offline GRPO recipes resolve their input files relative to the launch directory. For the optional comparison, fold the relevant SFT adapter to `selected-mini` with `sob_training_export.py`. Use the frozen training rows and proof as inputs to the corresponding rollout collector. Gate 9c uses `collect` from `sob_mode_grpo.py` and converts the verified output to `grpo-typed-input` with `sob_mode_grpo_data.py`. Gate 9b uses the `sob_offline_grpo.py` CLI to write `grpo-rows.jsonl`. Run `scripts/training/grpo/offline.py` with the matching recipe from that work directory. The submission uses the SFT checkpoint.
