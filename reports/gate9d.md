# Gate 9d submission staging

Gate 9c SFT checkpoint 74 is staged for the `ft-inkling` submission. The frozen SOB leaderboard claim remains **NO-GO** because the adapter's 86.70% lower bound falls below 87.42%. The release branch, Hugging Face repositories and X post await publication. `final_review` is `false`. [Submission draft](../competition/SUBMISSION.md) · [Writeup](../competition/SOB_WRITEUP.md)

The deadline is December 13 at 11:59 PM PT, or December 14 at 07:59 UTC. [Organizer update](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/competition/submission.yaml#L9)

## Frozen training and results

The original rank-16 attention LoRA recipe runs 148 optimizer steps on one H200 with a cosine schedule and a learning rate of 0.00005. It saves checkpoint 74 mid-run. Both copies of the step 74 adapter match byte for byte. This package evaluates that artifact and preserves the full recipe. [Recipe](../configs/competition/inkling_mini_sob_lora.yaml) · [Training and evaluation commands](../competition/SOB_REPRODUCE.md)

| Full historical result | SOB Overall | 95% CI | Math ON | MMLU ON |
| --- | ---: | ---: | ---: | ---: |
| Stock Mini | 86.51% | 86.02–86.96% | 50/50 | 223/300 |
| Gate 9c SFT step 74 | 87.12% | 86.70–87.51% | 49/50 | 233/300 |
| Gate 9c SFT plus offline GRPO step 40 | 87.13% | 86.73–87.54% | 46/50 | 225/300 |

For step 74 against GPT-5.4, the paired Overall difference is +0.10 percentage points and the 95% interval is −0.30 to +0.49 points. The paired bootstrap makes 4,000 draws stratified by split, keeps repeated record identities together, and runs the official composite for both models at each draw. The interval supports the model card's statistical tie wording. It leaves the frozen leaderboard rule in force. [Paired calculation](gate9d-paired.json) · [Full scores](gate9c.md#full-official-evaluation)

## Data and release files

The exact order of the 1,941 SOB rows, 1,059 stock traces, and 529 OpenAssistant rows is preserved. The dataset card identifies all sources and versions, quotes the open-weight Model AUP, and distinguishes the hosted Tinker output clause. The traces came from direct inference with pinned open weights on Modal. The compilation and its adaptations use CC BY-SA 4.0 and retain the upstream licence notices. [Source overlap evidence](gate9c-data.json) · [Inkling model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Model AUP](https://thinkingmachines.ai/model-acceptable-use-policy/)

The staging directory is `~/Projects/hf-publishing/gate9d`. Its `README.md` links both Hugging Face packages and the guarded publication commands. Both cards loaded through the Hub card parser. The standard JSON loader read all 3,529 canonical rows. The verifier checked the four zero-overlap fields, the prepared training archive, and all 120 LoRA tensor pairs. Gitleaks covered the uploaded file set and archive contents. [Reproduction commands](../competition/SOB_REPRODUCE.md)

| File | SHA-256 |
| --- | --- |
| `train.jsonl` | `800f160cdd86f3f672545d209691e8f96b4aacf529f855ff1b27eee7624b7d9e` |
| `proof.json` | `2b27c099c1d558c400adff4fcb51be30a7800dcf580916680a2d3f4b4b1f1be4` |
| `reproduction/prepared.tar.gz` | `d3bc2c361d142d4bb57f5fadfd4644f9aaa12f76902e3c8823113a14a257badf` |
| `adapter_config.json` | `878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0` |
| `adapter_model.safetensors` | `103c4e81da436f98c89e7c55e27b4dd1ea10d27fd5d2a6839813f0797312fe8f` |

## Verification

The local `sob-submission` branch starts at the recorded competition base and contains the SOB work and its helper dependencies. A clean clone resolved the original training command against the staged dataset. The recorded base checkout resolved the manifest's `run.command` with the prepared archive. It uses only the base Halo trainer. The evaluation dry run resolved the published input pins and the two models. CPU replay scored two physical rows from each official split for each model and dispatch slot. The replay reports that its completions were recorded earlier.

The live pipeline check on one B200 passed for both models and all three seeds. It generated 36 responses across two physical rows per split. The runner checked the stock revision and both adapter file hashes before generation. The local log connection failed during the adapter run. The sandbox exited successfully, and its archived output supplied both models' six scored runs. [Live smoke evidence](gate9d-smoke.json)

Ruff and eight focused CPU tests passed in the Hopper image. The CPU bake reproduced 1,180 packed sequences, 4,538,363 input tokens and 145,090 supervised thought tokens. The broader convention run recorded 27 failures and 19 errors. It caught a test entry-point issue and an external scorer path that the reference checker treated as internal. Both were fixed and the targeted convention checks passed on the release tree. The [close-out](gate9d-closeout.md#conventions) records the full reruns and the clean upstream comparison.

Gate 9d compute cost was approximately $1.80 at list rates. This includes two early smoke launches that ended before inference and the CPU checks. The optional H200 training reproduction was deferred while the publication prerequisites remain open.

## Submission checklist

PASS means the staged field or check meets the requested Gate 9d scope. Public availability and full judge measurements have separate checks.

| Manifest field or release check | Status | Evidence or remaining work |
| --- | --- | --- |
| `schema`, `track`, `base_commit`, `extra.model` | PASS | Official key structure, `ft-inkling`, pinned base lineage and Mini Hub ID. |
| `title`, `description`, `notes`, `limitations` | PASS | Step 74 scope, frozen NO-GO and limitations documented. |
| `run.command`, `run.config`, `run.gpus`, `run.hardware` | PASS | Base and release CPU resolution with prepared archive, unchanged recipe, one H200. |
| `run.minutes` | PASS | 31.6 minutes for the completed 148-step command on one H200. Clean-checkout resolution was checked on CPU. [Timing record](halo-compliance.md) |
| `result.metric`, `result.unit`, `result.baseline`, `result.value`, `result.seed`, `result.conditions` | PASS | The manifest describes the historical single runs and the repeated measurements. |
| `result.repeats` | PASS | Three full measured runs per model. [Repeat evidence](gate9d-repeats.json) |
| `finetune.command` | PASS | Portable wrapper executes the full original Halo training command. |
| `finetune.recipe` | PASS | Byte-identical 148-step LoRA YAML. |
| `finetune.checkpoint` | PASS | Staged `achu-mohith/inkling-mini-sob-checkpoint-74` placeholder and verified adapter. |
| `finetune.dataset` | PASS | Staged `achu-mohith/inkling-mini-sob-gate9c-data` placeholder and complete mix. |
| `finetune.dataset_code` | PASS | Public mix builder, with prompt and teacher generation commands in the reproduction guide. |
| `finetune.generated_with` | PASS | Self-hosted stock Mini inference on Modal. |
| `finetune.eval_command` | PASS | One command for stock and adapter at three seeds. Clean CPU resolution and live six-item smoke passed. |
| `finetune.eval_data` | PASS | Public `interfaze-ai/sob` with revision and file hashes fixed in the evaluator. |
| `finetune.post` | FAIL | X post URL awaits publication. |
| `writeup` | PASS | The static Space is staged locally and its address is in the manifest. Check signed-out public access before final review. |
| `builds_on`, `artifacts`, `agents` | PASS | Attribution, tracked results and agent record in manifest. |
| `partner_tracks`, `partner.used` | PASS | Modal use and approximate compute are recorded in section 6 and the writeup. |
| `trajectories` | PASS | The scanned 21-session archive is tracked at `competition/trajectories.tar.gz`. |
| `optimization`, `result.points` | PASS | Both sections are empty for this entry. |
| `final_review` | PASS | `false` as requested. |
| Public fork and Hugging Face availability | FAIL | Release branch and packages are staged locally. Public publication and anonymous access checks are pending. Confirm that the competition App is installed on the public fork before final review. |

Publish the local `sob-submission` branch as `sob` in the existing public fork when authorized. Publish the checked dataset and adapter with the staged scripts, then verify all public links signed out. Record the full reproducible measurements and the X post before final review. [Rules for final review](../AGENTS.md#before-the-final-submission)


## Final packaging

The static [writeup Space](https://huggingface.co/spaces/achu-mohith/inkling-mini-sob-writeup) renders the competition writeup with absolute source links to the public `sob` branch. Its platform table covers Halo, Modal, and Hugging Face. The Space and the two cards identify the White Circle Halo Competition and name Halo as the training framework.

The two reported score gaps use different evidence.

| Gap | Unrounded calculation in percentage points | Release wording |
| --- | --- | --- |
| Held-out SOB development floor minus checkpoint 74 dev Overall | 88.68328448664133 − 87.9773345584894 = 0.70594992815193 | Missed the SOB dev floor by 0.71 points. |
| GPT-5.4 official Overall upper bound minus checkpoint 74 official Overall lower bound | 87.41618581417097 − 86.70074015411073 = 0.71544566006024 | Fell 0.72 points short of the frozen confidence-bound rule. The SOB leaderboard claim stays **NO-GO**. |

[Held-out selection scores](gate9c-selection.json) · [Official bootstrap bounds](gate9c-sft.json)

The completed 148-step SFT training command took 31 minutes 36 seconds on one H200. The complete Modal sandbox took 32.05 minutes. The manifest uses the training-command time, 31.6 minutes. [Training command and timing](halo-compliance.md) · [Sandbox cost ledger](gate9c.md#cost-and-verification)

### Three-seed evaluation estimate

Before launch, the estimate was 40–50 minutes and $6.40–$8.00 on one Modal B200 with four physical CPU cores and 64 GiB RAM. The submission evaluator runs stock Mini and checkpoint 74 in sequence. Each model reuses its loaded engine across the three seed slots. Six full evaluations would generate 31,944 responses.

The recorded generation time was 276.63 seconds for stock and 250.94 seconds for checkpoint 74. The historical single-run commands took 678.37 and 643.71 seconds, respectively, including setup and scoring. Adding two additional generation sweeps per model gives 39.62 minutes before the extra scoring. The upper end allows for scoring and setup variation. The reserved-resource rate is about $0.002666 per second. The estimate excludes billing discounts, retries and unusual cold downloads. [Stock timing](gate9b-stock.json) · [Checkpoint 74 timing](gate9c-sft.json) · [Submission evaluator](../scripts/competition/sob_submission_eval.py) · [Modal Sandbox pricing](https://modal.com/pricing#sandbox-pricing)

### Repeated measurements

One Modal B200 ran stock Mini and checkpoint 74 on the same 5,324 official items at each seed. Every run used greedy decoding with thinking off, three model passes, and a 2,048-token cap. The evaluator scored all 31,944 responses.

| Measurement | Stock Mini Overall | Checkpoint 74 Overall |
| --- | ---: | ---: |
| Historical full run | 86.5083% | 87.1159% |
| Seed 902027 | 86.6483% | 87.0633% |
| Seed 902028 | 86.6301% | 87.0774% |
| Seed 902029 | 86.6251% | 87.1095% |
| Three-seed mean | 86.6345% | 87.0834% |

The repeat means differed from the historical runs by +0.1262 points for stock and -0.0325 points for checkpoint 74. Both differences are within 0.3 points, so the manifest uses the historical scores. Each interval in the repeat evidence bootstraps items within its run. The repeat mean averages the three point estimates. [Repeat evidence](gate9d-repeats.json)

The first sandbox exited during setup after 15.2 seconds. The inference image lacked Git. The completed sandbox downloaded the evaluator files from the pinned public revision and checked their hashes. It ran for 39.70 minutes. The two attempts cost an estimated $6.39 at Modal list rates. The combined reservation stayed below the $10 cap at $9.58.


### Trajectory archive

The archive contains 21 Codex session files from the Gate 9 submission and its Halo worktrees, with 12,269 retained records. The scrub removed account and runtime metadata, omitted 1,148 private instruction records and 8,214 duplicate or runtime records, and replaced the sensitive entries below with `[REDACTED]`.

| Redaction category | Count |
| --- | ---: |
| Local personal paths | 3,483 |
| Email-shaped strings | 164 |
| Excluded project references | 60 |
| Credential-pattern matches | 11 |
| Credential-source record payloads | 4 |
| Scanner-flagged record payloads | 73 |
| Opaque payloads and fields, including encrypted reasoning | 3,787 |

TruffleHog 3.100.1 found zero verified or unverified matches in its final offline filesystem scan. Gitleaks found zero matches in the sanitized files and in a separate scan that expanded the final archive. The residual text scan found zero personal paths, email addresses, excluded references or token patterns. Findings were handled without printing matched values.

The archive is 6,060,434 bytes and fits under the 10 MB limit. Its members match the scanned copies. Its SHA-256 is `5edcc061bdfdffb870bccd9156dfec7277a57616d2d901e625f3ccae5bbf337c`. The fork push carries the archive referenced by the manifest. [Trajectory archive](../competition/trajectories.tar.gz)

### Handoff

The manifest enters the Modal best-use track and records the approximate H200 and B200 compute in section 6. Its `finetune.post` field is empty and `final_review` is false. Check the public dataset, adapter, trajectory archive, and Space signed out after publishing. The final entry requires the X post linking the Space. The repeat measurements are recorded above.
