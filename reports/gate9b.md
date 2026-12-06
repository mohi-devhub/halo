# Gate 9b SOB baseline and post-training

**NO-GO.** SFT, fixed by the fresh dev scores, reached 88.10% [87.72–88.50] Overall. GPT-5.4 is at 87.02% [86.62–87.42]. Math fell from 50/50 to 5/50. MMLU fell from 223/300 to 217/300.

## Full official evaluation

| Model | Overall | Text | Image OCR | Audio transcripts | Publisher rank |
| --- | --- | --- | --- | --- | --- |
| Stock Mini | 86.51% [86.02–86.96] | 82.96% [82.21–83.67] | 56.55% [51.89–60.87] | 20.45% [17.05–24.05] | #5 of 31 |
| SFT | 88.10% [87.72–88.50] | 84.33% [83.59–85.08] | 59.81% [55.59–63.64] | 20.58% [17.03–24.52] | #1 of 31 |
| SFT + GRPO | 87.99% [87.60–88.37] | 84.11% [83.35–84.87] | 59.93% [55.71–63.93] | 20.97% [17.32–24.72] | #1 of 31 |
| GPT-5.4 | 87.02% [86.62–87.42] | 82.55% [81.80–83.31] | 54.61% [49.89–59.06] | 17.98% [14.75–21.49] | #1 |

Each bracket is a 95% interval in percent. The publisher table was rechecked on December 7 IST. The rank is an estimated insertion into that table. The pinned GitHub archive has a larger roster.

| Model | Publisher rank | Pinned GitHub rank |
| --- | --- | --- |
| Stock Mini | #5 of 31 | #4 of 36 |
| SFT | #1 of 31 | #1 of 36 |
| SFT + GRPO | #1 of 31 | #1 of 36 |

### Overall components

| Metric | Stock Mini | SFT | SFT + GRPO | GPT-5.4 |
| --- | --- | --- | --- | --- |
| Overall | 86.51% [86.02–86.96] | 88.10% [87.72–88.50] | 87.99% [87.60–88.37] | 87.02% [86.62–87.42] |
| Coverage | 100.00% [100.00–100.00] | 100.00% [100.00–100.00] | 100.00% [100.00–100.00] | 100.00% [100.00–100.00] |
| Value Accuracy | 80.29% [79.55–80.98] | 81.71% [81.03–82.42] | 81.52% [80.79–82.23] | 79.77% [79.05–80.51] |
| Faithfulness | 86.79% [86.05–87.45] | 87.54% [86.84–88.21] | 87.42% [86.70–88.10] | 86.87% [86.17–87.59] |
| JSON Pass | 97.84% [97.42–98.20] | 99.37% [99.16–99.58] | 99.39% [99.17–99.60] | 99.31% [99.08–99.53] |
| Path Recall | 97.28% [96.87–97.67] | 98.42% [98.19–98.65] | 98.47% [98.23–98.70] | 98.85% [98.60–99.08] |
| Structure Coverage | 96.81% [96.39–97.18] | 98.32% [98.09–98.54] | 98.37% [98.13–98.58] | 98.10% [97.86–98.33] |
| Type Safety | 97.84% [97.42–98.20] | 99.37% [99.16–99.58] | 99.39% [99.17–99.60] | 99.31% [99.08–99.53] |
| Perfect Response | 48.71% [47.40–50.07] | 51.98% [50.69–53.31] | 51.35% [50.03–52.69] | 46.93% [45.60–48.32] |

### Split metrics and generation

| Model | Split | JSON Pass | Value Accuracy | Perfect Response |
| --- | --- | --- | --- | --- |
| Stock Mini | text | 98.45% [98.07–98.78] | 82.96% [82.21–83.67] | 50.48% [49.10–51.86] |
| Stock Mini | image | 91.20% [87.17–94.82] | 56.55% [51.89–60.87] | 10.30% [6.46–14.52] |
| Stock Mini | audio | 86.01% [79.07–92.11] | 20.45% [17.05–24.05] | 0.00% [0.00–0.00] |
| SFT | text | 99.89% [99.78–99.98] | 84.33% [83.59–85.08] | 54.01% [52.66–55.42] |
| SFT | image | 97.67% [95.39–99.50] | 59.81% [55.59–63.64] | 7.97% [4.64–11.71] |
| SFT | audio | 82.51% [75.51–89.47] | 20.58% [17.03–24.52] | 0.00% [0.00–0.00] |
| SFT + GRPO | text | 99.85% [99.72–99.95] | 84.11% [83.35–84.87] | 53.33% [51.94–54.73] |
| SFT + GRPO | image | 96.68% [94.12–99.00] | 59.93% [55.71–63.93] | 8.47% [5.02–12.33] |
| SFT + GRPO | audio | 86.88% [79.94–92.98] | 20.97% [17.32–24.72] | 0.00% [0.00–0.00] |

| Model | Split | Items | Seconds per item | Mean thinking tokens | Length-capped |
| --- | --- | --- | --- | --- | --- |
| Stock Mini | text | 5000 | 0.037 | 0 | 0 |
| Stock Mini | image | 209 | 0.101 | 0 | 5 |
| Stock Mini | audio | 115 | 0.614 | 0 | 8 |
| SFT | text | 5000 | 0.034 | 0 | 0 |
| SFT | image | 209 | 0.086 | 0 | 2 |
| SFT | audio | 115 | 0.508 | 0 | 18 |
| SFT + GRPO | text | 5000 | 0.034 | 0 | 0 |
| SFT + GRPO | image | 209 | 0.083 | 0 | 3 |
| SFT + GRPO | audio | 115 | 0.479 | 0 | 14 |

Generation time divides the sum of decode-batch wall times by item count. The complete job times include engine setup and fixture checks.

The JSON files include all eleven official per-split metrics with weighted and unweighted intervals. [Stock metrics](gate9b-stock.json) · [SFT metrics](gate9b-sft.json) · [SFT + GRPO metrics](gate9b-grpo.json)

The best published Value Accuracy scores by modality are text 84.51% [83.75–85.26] from Gemini-3.1-Pro-Preview, image 67.22% [63.33–70.98] from Gemma-4-31B, audio 23.69% [20.15–27.37] from Gemini-2.5-Flash. [Publisher leaderboard](https://interfaze.ai/leaderboards/structured-output-benchmark)

## Evaluation protocol

Stock and exported checkpoints use the pinned three-pass Inkling 2 Mini release and the same B200 vLLM engine. The common SOB prompts ask for one JSON object. Decoding is greedy with a 2,048-token cap and no JSON grammar. The OFF prompt requests zero effort and appends Mini's native final-text opener. Thinking markers are checked in the generated token IDs. Image inputs are the released OCR text. Audio inputs are the released meeting transcripts. [Gate 9a protocol](gate9a.md) · [Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/)

The official release has 5,000 text rows, 209 image rows and 115 audio rows. The evaluation retains physically distinct rows that share a record ID. The pinned scorer extracts JSON using its standard extraction code and evaluates the release's ground truth. [Dataset revision](https://huggingface.co/datasets/interfaze-ai/sob/tree/c118e38abdef6a8e1beba183405c70b28ff7d5a8) · [Official scorer](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/evaluate.py)

Overall is the mean of Value Accuracy, Faithfulness, JSON Pass, Path Recall, Structure Coverage, Type Safety and Perfect Response, multiplied by coverage. The publisher combines weighted split metrics with source weights 13,054, 602 and 343. Perfect Response uses text and image. The CIs are percentile intervals from 2,000 item bootstrap draws within each split, with weights and Overall recomputed for each draw. The same method was applied to the archived leader rows. The publisher page rounds its scores to one decimal. The pinned code snapshot stores exact scores and has a different roster. [Overall implementation](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/scripts/build_leaderboard.py) · [Live leaderboard](https://interfaze.ai/leaderboards/structured-output-benchmark)

## Training and development data

The public non-eval text corpus has 19,665 rows. The split proof removes the 379 Gate 9a source matches and 39 other context matches, then removes duplicate record rows, invalid targets and rows reserved for development. The audited pool contains 17,826 examples that fit the 4,096-token window. The H200 run used a fixed 3,000-row SOB sample and 529 general-chat pairs, making general chat 14.99% of the 3,529 training rows. The packed training input has 6,621,343 tokens in 1,852 sequences. General chat contributed 103,016 input tokens (1.56%) and 82,382 labelled assistant tokens (22.93%). The assistant labels include the native final-text markers, canonical gold JSON and the stock sampling end token. [Overlap proof](gate9b-data.json) · [Data builder](../scripts/competition/sob_training_data.py)

The proof checks source and record IDs, normalized SHA-256 hashes and exact five-word shingle containment at 90% of the shorter context, with at least eight distinct shingles. The final overlap count is zero against the full official release, the dev set and the frozen MMLU and math probes under these checks. Local and Modal CPU runs produced the same train and dev digests. The official splits did not supply training targets.

Development contains 500 separate HotpotQA-derived text rows, 64 original OCR-style examples and 64 original transcript-style examples. The release reserves all real image and audio rows for the official evaluation. The checkpoint rule uses the mean of the three dev Value Accuracy scores, with the earlier checkpoint on a tie. The 768-token dev cap covers the longest dev gold answer. Selection runs before the official adapted evaluation.

| Source | Licence | Use |
| --- | --- | --- |
| [SOB release](https://huggingface.co/datasets/interfaze-ai/sob/blob/c118e38abdef6a8e1beba183405c70b28ff7d5a8/LICENSE) and [scorer](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/LICENSE) | MIT | Release and scoring code |
| [HotpotQA](https://hotpotqa.github.io/) | CC BY-SA 4.0 | SOB text and held-out text |
| [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench#license) | ODC-BY 1.0 database rights | OCR eval. The source PDFs can carry separate rights. |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) | CC BY 4.0 | Transcript eval |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) | Apache 2.0 | General chat |
| [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) | MIT | General evaluation |
| Procedural OCR, transcript and arithmetic prompts | Original | Development and general evaluation |
| [Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) | Apache 2.0 | Stock checkpoint |

Halo's post-training rule says, "Your training data must not overlap your eval: the judges check for duplicates and test on fresh items." A private gate result still needs the competition's submission process. [Halo track rules](../README.md#tracks)

## Checkpoint selection

Halo SFT ran one epoch, 232 steps, with rank-16 attention LoRA on one H200. The packed input carried 359,279 supervised assistant tokens and zero reasoning tokens. The dev rule selected checkpoint-232 at 94.55% before export. The 64 OCR-style and 64 transcript-style dev items reached 100% across SFT checkpoints, so text drove the SFT selection. The export folded the adapter into the five BF16 attention projections in each text layer. A byte comparison verified the untouched portions of all affected weight shards. The four adapters and trainer states are saved under `/sft` in the private Modal scratch volume. [SFT recipe](../configs/competition/inkling_mini_sob_lora.yaml) · [Fold verifier](../scripts/competition/sob_training_export.py)

Offline GRPO started from the selected SFT weights and trained a fresh rank-16 attention adapter for 40 steps. It collected 12,000 samples over 3,000 audited SOB prompts at temperature 0.7 with seed 90903. Reward was official item Value Accuracy plus one point for a bare valid JSON object. 1,550 groups had varied rewards. General chat rows lack SOB schemas and received no rollout. The dev rule selected GRPO checkpoint-20 at 94.05%. The dev scores fixed the submission nominee as SFT before the GRPO official eval. The GRPO adapters and trainer states are saved under `/grpo` in the same scratch volume. [GRPO recipe](../configs/competition/inkling_mini_sob_offline_grpo.yaml) · [Rollout scorer](../scripts/competition/sob_offline_grpo.py)

| Method | Checkpoint | Text VA | OCR VA | Transcript VA | Dev mean |
| --- | --- | --- | --- | --- | --- |
| SFT | 58 | 79.05% | 100.00% | 100.00% | 93.02% |
| SFT | 116 | 82.60% | 100.00% | 100.00% | 94.20% |
| SFT | 174 | 83.18% | 100.00% | 100.00% | 94.39% |
| SFT | 232 (selected) | 83.65% | 100.00% | 100.00% | 94.55% |
| SFT + GRPO | 20 (selected) | 82.16% | 100.00% | 100.00% | 94.05% |
| SFT + GRPO | 40 | 82.45% | 99.38% | 100.00% | 93.94% |

## Thinking ON general checks

| Model | MMLU with 95% interval | Math with 95% interval | Thinking MMLU / math | Capped MMLU / math |
| --- | --- | --- | --- | --- |
| Stock Mini | 223/300 [69.33–79.33] | 50/50 [100.00–100.00] | 300 / 50 | 65 / 0 |
| SFT | 217/300 [67.33–77.33] | 5/50 [2.00–20.00] | 136 / 4 | 31 / 0 |
| SFT + GRPO | 226/300 [70.67–80.00] | 4/50 [2.00–16.00] | 146 / 4 | 27 / 0 |

| Model | Paired MMLU change | Paired math change |
| --- | --- | --- |
| SFT | -2.00 pp [-6.00, +2.00] | -90.00 pp [-98.00, -80.00] |
| SFT + GRPO | +1.00 pp [-3.67, +5.67] | -92.00 pp [-98.00, -84.00] |

The B200 probes use the established 300 MMLU questions and 50 arithmetic word problems, native high effort, greedy decoding and a 2,048-token cap. The Thinking column counts nonempty native thinking blocks. CIs for change resample the same questions in both models. [General probe results](gate9b-general.json)

## Decision rule

The primary route requires the nominee's Overall lower bound to exceed the current leader's upper bound. The alternate route requires a positive lower bound on each paired split difference. A split with ambiguous pairing uses non-overlapping marginal intervals. Both routes require MMLU and math point scores at least as high as stock. The nominated checkpoint or method comes from dev scores.

| Model | Overall intervals clear leader | All three split intervals clear leader | General checks retained | Gate |
| --- | --- | --- | --- | --- |
| SFT | Yes | No | No | NO-GO |
| SFT + GRPO | Yes | No | No | NO-GO |

SFT scored +1.08 points against GPT-5.4 on Overall. Its lower bound is 87.72%, and the upper bound for GPT-5.4 is 87.42%. Text Value Accuracy changed by +1.78 points [+1.12, +2.45]. Image Value Accuracy changed by +5.20 points [+1.12, +9.17]. Audio Value Accuracy changed by +2.60 points [-0.37, +5.54]. The nominee fell below stock on at least one general probe. No competition result was submitted.

## Cost and checks

The conservative Modal estimate was $1.81 of the $10 stock confirmation cap and $18.51 of the $25 training and evaluation cap, including CPU work. The estimate charges sandbox wall time at the reserved GPU, CPU and memory rates. Rollout collection occupied 205.3 seconds of the SFT evaluation sandbox. [Modal rates](https://modal.com/pricing)

| Stage | Hardware | Time | Estimated cost |
| --- | --- | --- | --- |
| Full stock SOB | 1 B200 | 11.31 min | $1.81 |
| Model staging | CPU | 1.67 min | $0.04 |
| Data build and pack | CPU | 5.19 min | $0.15 |
| Final in-image checks | CPU | 5.85 min | $0.09 |
| Focused in-image checks | CPU | 1.67 min | $0.03 |
| Initial in-image checks | CPU | 6.94 min | $0.11 |
| Base convention checks | CPU | 6.07 min | $0.10 |
| Branch convention checks | CPU | 5.68 min | $0.09 |
| Stock general checks | 1 B200 | 4.69 min | $0.75 |
| SFT | 1 H200 | 46.42 min | $6.08 |
| SFT freeze and export | CPU | 1.24 min | $0.04 |
| SFT eval, general checks and rollouts | 1 B200 | 15.32 min | $2.45 |
| Offline GRPO | 1 H200 | 6.69 min | $0.88 |
| GRPO freeze and export | CPU | 1.12 min | $0.04 |
| GRPO eval and general | 1 B200 | 8.41 min | $1.34 |
| SFT dev step 58 | 1 B200 | 7.43 min | $1.19 |
| SFT dev step 116 | 1 B200 | 7.32 min | $1.17 |
| SFT dev step 174 | 1 B200 | 8.05 min | $1.29 |
| SFT dev step 232 | 1 B200 | 7.84 min | $1.25 |
| GRPO dev step 20 | 1 B200 | 4.52 min | $0.72 |
| GRPO dev step 40 | 1 B200 | 4.40 min | $0.70 |

Ruff and 53 focused Halo CPU tests passed, with 3,863 subtests. The final in-image run also passed all 11 Gate 9b tests. The full Halo convention suite reported the same 23 failures and 19 errors on the base and on the finished code, with identical failure IDs. Raw run logs and response rows are in `/tmp/halo-gate9b`.
