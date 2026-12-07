# Halo compliance check

Gate 9d stages Gate 9c SFT checkpoint 74 for `ft-inkling`. The submission still requires publication and the full three-seed result. The frozen SOB leaderboard decision remains NO-GO. [Packaging checklist](gate9d.md)

## 1. Judging and retraining (PASS)

> ONE command that scores a model. We run it on the base model and on yours, 3 seeds.

[Manifest `finetune.eval_command`](../competition/submission.yaml)

White Circle also reruns leading recipes to verify reproducibility. Provide the exact adapter, recipe, training inputs and both commands. [Competition Terms, section 7.1](https://whitecircle.com/halo/competition/terms#7-judging)

## 2. Halo SFT and Modal (PASS)

> Every training script takes a YAML config file as its first positional argument.

[Halo configuration reference](../agent-docs/reference/configuration-reference.md#L3)

Both gates used `sob_training.py` to resolve dataset and output paths and execute `scripts/training/sft.py`. Modal provided the documented public Hopper 1.3.0 image, one H200 and storage. The public entry point resolves paths from its working directory and uses the same underlying wrapper and YAML. [Original wrapper](../scripts/competition/sob_training.py#L84) · [Recipe](../configs/competition/inkling_mini_sob_lora.yaml) · [Modal docs](../human-docs/modal.md#L25) · [Reproduction](../competition/SOB_REPRODUCE.md)

## 3. Hardware, sequence length and time (PASS)

> rows up to about 10k tokens fit

[Halo Mini model guide](../human-docs/models.md#L26)

The 10k figure is a memory measurement under a 94 GiB cap. One H200 ran the 4,096-token recipe. The largest original row held 4,070 tokens. The adapter saved about 15 minutes 52 seconds after Halo startup. The complete 148-step training command took 31 minutes 36 seconds, and the full sandbox took 32 minutes 3 seconds. The manifest says, "Apart from retraining and evaluating a model, the whole rerun has 30 minutes." The measured-effect time limit in the optimization rules belongs to `opt-*`. [Gate 9c record](gate9c.md#training-and-checkpoint-selection) · [Manifest section 2](../competition/submission.yaml) · [Optimization rule](../AGENTS.md#optimization-tracks)

## 4. Offline GRPO (PASS)

> Offline GRPO trains on pre-collected, off-policy data: several completions per prompt, each with a pre-computed reward.

[Halo offline GRPO docs](../agent-docs/training-methods/grpo/offline.md#L3)

Gate 9c used `scripts/training/grpo/offline.py` for its later comparison. Generation and scoring prepared the grouped rows before the 40-step H200 run. The submitted adapter comes from SFT. [Offline recipe](../configs/competition/inkling_mini_sob_mode_offline_grpo.yaml) · [Gate 9c record](gate9c.md#training-and-checkpoint-selection)

## 5. Data eligibility and staging (PASS)

> Training data must not overlap the eval: the judges check for exact and near duplicates, test on fresh items and run a general check for regressions.

[Halo post-training rule](../AGENTS.md#post-training-tracks)

The recorded source-ID, hash and near-duplicate checks found zero overlaps. The 3,529-row mix and matching adapter are staged in Hugging Face format. The dataset card lists the upstream licences and applies CC BY-SA 4.0 to the release. Publication remains pending under the `a private model or dataset is judged as missing` rule. [Competition Terms, sections 4.2 and 6.2](https://whitecircle.com/halo/competition/terms#4-submissions) · [Frozen proof](gate9c-data.json) · [Stage and publication status](gate9d.md)

## 6. Exact checkpoint in the manifest (PASS)

> Do not add, rename or remove a field, and do not change `schema`

[Manifest schema rule](../AGENTS.md#the-manifest)

The existing `finetune.checkpoint` field identifies the saved step 74 adapter. The documented command runs the original 148-step schedule. The trainer's `max_steps: 74` would change the cosine schedule, so it is absent from the recipe. [Manifest](../competition/submission.yaml) · [Checkpoint selection](../competition/SOB_REPRODUCE.md)
