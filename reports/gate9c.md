# Gate 9c thinking-ON recovery

**NO-GO for submission.** Gate 9c SFT step 74 reached 87.12% [86.70–87.51] Overall, 49/50 math and 233/300 MMLU. The result fell short on development eligibility and the SOB confidence bound.

## Diagnosis

The original 50 math items requested native high effort. Stock emitted a nonempty thought on 100% of items. The Gate 9b nominee emitted one on 8%. All 45 misses lacked thinking and none hit the output cap. Format and wrong-after-thinking counts refer to uncapped failures with a thought block. The logged data cannot distinguish secondary format errors from arithmetic errors among the no-thinking answers. [Diagnosis evidence](gate9c-diagnosis.json)

| Measure | Stock | Gate 9b step 232 |
| --- | --- | --- |
| Native thinking present | 50/50 | 4/50 |
| Correct answers | 50/50 | 5/50 |
| Capped answers | 0/50 | 0/50 |
| Mean thinking tokens | 133.02 | 6.18 |
| Median thinking tokens | 91.5 | 0.0 |
| Total thinking tokens | 6651 | 309 |
| No thinking failures | 0 | 45 |
| Truncated failures | 0 | 0 |
| Wrong after thinking | 0 | 0 |
| Format after thinking | 0 | 0 |

## Model and data

The mix contains 3,529 rows. Stock Mini generated 1,440 candidate traces and 1,440 passed both checks. The selected traces include 691 arithmetic and 368 other integer-answer reasoning prompts.

| Source | Requested thinking effort | Rows | Share |
| --- | --- | --- | --- |
| SOB | OFF (none) | 1941 | 55.00% |
| Verified stock traces | ON (high) | 1059 | 30.01% |
| Existing general chat | Low | 529 | 14.99% |

The mix reuses the Gate 9b provenance filters, including the 379 flagged rows. The CPU audit checked official SOB, the original general eval and both dev sets using source IDs, normalized hashes and five-word shingles. Near duplicates meet 90% containment of the shorter context with at least eight distinct shingles. All four overlap counts were zero. The teacher prompts and the 100 math dev items are original and use distinct prompt families. The teacher verifier checks exact integer correctness, complete native thought and final blocks, and token-for-token replay in Mini's template. [Mix proof](gate9c-data.json) · [Gate 9b licence and split audit](gate9b.md#training-and-development-data)

The retained OpenAssistant data uses its original low-effort prompt and final-only targets. The original procedural prompts and the Apache-2.0 stock Mini supply all added reasoning traces. The same pinned Mini checkpoint starts SFT. [Stock Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

## Training and checkpoint selection

One H200 ran the unchanged Gate 9b LoRA recipe at 5e-5 for one epoch and 148 steps. The pack contains 1,180 sequences with 4,538,363 input tokens and 145,090 supervised thought tokens. [Unchanged SFT recipe](../configs/competition/inkling_mini_sob_lora.yaml)

The first Modal training job ended after the log connection reset at step 80. Its step 74 adapter lacked optimizer state for an exact resume. The completed job restarted from the pinned stock weights with the same recipe, seed and data. The restart reused earlier dev scores for byte-identical adapters and configs at steps 37 and 74.

The SOB floor is 88.68% Overall. The math floor is 90/100. Both thresholds come from reference results on the frozen development sets. The SOB comparison recomputes the official seven-metric Overall on all 628 SOB dev items. The math comparison uses 100 disjoint original problems. The rules use the higher SOB Overall among qualifying checkpoints, followed by more correct math answers and the earlier step. If none qualify, the smallest worst shortfall identifies a diagnostic checkpoint.

| Model or step | SOB dev Overall | Math dev | Status |
| --- | --- | --- | --- |
| Stock Mini | 87.16% | 100/100 | Math reference |
| Gate 9b SFT | 89.18% | 6/100 | SOB reference |
| SFT step 37 | 86.62% | 100/100 | SOB below floor |
| SFT step 74 | 87.98% | 92/100 | Diagnostic |
| SFT step 111 | 88.46% | 84/100 | Both below floor |
| SFT step 148 | 88.60% | 87/100 | Both below floor |
| GRPO step 40 | 87.55% | 84/100 | Diagnostic |

The dev comparison froze Gate 9c SFT step 74 as the diagnostic run for the submission decision. No SFT checkpoint met both floors. Step 74 reached 92/100 on math dev and missed the SOB dev floor by 0.71 points. [Frozen dev scores](gate9c-selection.json)

One offline GRPO round sampled 14,116 continuations, four per mixed training item. 3,526 prompts kept at least two native replays. SOB used value accuracy and a JSON bonus. High-effort items used exact integer correctness and native thinking. General chat used word-token F1 against the original assistant answer. The H200 run saved steps 20 and 40. The budget reservation scheduled dev scoring for step 40. A CPU check proved the Arrow schema repair preserved all 3,526 prompts, completions and rewards after a loader error. The same development floors applied before any new official evaluation. [GRPO recipe](../configs/competition/inkling_mini_sob_mode_offline_grpo.yaml)

## Full official evaluation

| Model | Overall with 95% CI | Text Value Accuracy | OCR Value Accuracy | Transcript Value Accuracy | Projected rank |
| --- | --- | --- | --- | --- | --- |
| Stock Mini | 86.51% [86.02–86.96] | 82.96% [82.21–83.67] | 56.55% [51.89–60.87] | 20.45% [17.05–24.05] | #5 |
| Gate 9b SFT | 88.10% [87.72–88.50] | 84.33% [83.59–85.08] | 59.81% [55.59–63.64] | 20.58% [17.03–24.52] | #1 |
| Gate 9c SFT | 87.12% [86.70–87.51] | 82.36% [81.58–83.14] | 61.61% [57.56–65.53] | 20.94% [17.22–24.83] | #1 |
| Gate 9c SFT + GRPO | 87.13% [86.73–87.54] | 82.42% [81.65–83.19] | 61.34% [57.13–65.38] | 19.46% [15.99–23.17] | #1 |
| GPT-5.4 | 87.02% [86.62–87.42] | 82.55% [81.80–83.31] | 54.61% [49.89–59.06] | 17.98% [14.75–21.49] | #1 |

The complete official SOB run uses thinking OFF on 5,000 text, 209 OCR and 115 transcript items. Intervals use 2,000 item bootstrap draws, stratified by split. The pinned leaderboard code recomputes Overall on each draw. The runner uses Mini's native final-text opener and verifies zero native thinking in the continuations. The projected ranks use rounded scores from the 30-entry publisher table checked on 7 December 2026. [Publisher leaderboard](https://interfaze.ai/leaderboards/structured-output-benchmark) · [Official scoring code](https://github.com/InterfazeAI/sob/tree/da785a8521c8954283b2989d01e54d80c4e023c6)

| Run | Split | JSON Pass | Value Accuracy | Perfect Response | Seconds per item | Length-capped |
| --- | --- | --- | --- | --- | --- | --- |
| Gate 9c SFT | text | 99.64% [99.45–99.80] | 82.36% [81.58–83.14] | 51.06% [49.67–52.44] | 0.035 | 0 |
| Gate 9c SFT | image | 98.17% [96.12–99.67] | 61.61% [57.56–65.53] | 9.80% [5.97–14.00] | 0.091 | 3 |
| Gate 9c SFT | audio | 84.26% [77.26–90.38] | 20.94% [17.22–24.83] | 0.00% [0.00–0.00] | 0.513 | 17 |
| Gate 9c SFT + GRPO | text | 99.59% [99.38–99.77] | 82.42% [81.65–83.19] | 51.23% [49.91–52.64] | 0.034 | 0 |
| Gate 9c SFT + GRPO | image | 98.17% [96.15–99.67] | 61.34% [57.13–65.38] | 8.80% [5.28–12.81] | 0.089 | 2 |
| Gate 9c SFT + GRPO | audio | 86.01% [79.13–92.11] | 19.46% [15.99–23.17] | 0.00% [0.00–0.00] | 0.489 | 15 |

Machine-readable results contain every official metric and interval. [SFT results](gate9c-sft.json) · [GRPO results](gate9c-grpo.json)

## General checks

| Model | MMLU with 95% CI | Math with 95% CI | Math with native thinking | Mean math thinking tokens |
| --- | --- | --- | --- | --- |
| Stock Mini | 223/300 [69.33–79.33] | 50/50 [100.00–100.00] | 50/50 | 133.02 |
| Gate 9b SFT | 217/300 [67.33–77.33] | 5/50 [2.00–20.00] | 4/50 | 6.18 |
| Gate 9c SFT | 233/300 [73.00–82.33] | 49/50 [94.00–100.00] | 49/50 | 125.48 |
| Gate 9c SFT + GRPO | 225/300 [70.00–80.00] | 46/50 [84.00–98.00] | 46/50 | 109.32 |

The same frozen items request high effort with greedy generation and a 2,048-token cap. Reported thinking counts require a nonempty native thought block. The intervals use 10,000 item bootstrap draws. [General checks](gate9c-general.json)

## Submission decision

| Check | Floor | Observed |
| --- | --- | --- |
| SOB Overall lower bound | Above 87.42% | 86.70% |
| Thinking ON math | At least 46/50 | 49/50 |
| Thinking ON MMLU | At least 214/300 | 233/300 |
| Development selection | Both floors | Diagnostic only |

The decision uses the dev-frozen run and requires all three final thresholds. The official evaluation remained outside checkpoint selection.

## Cost and verification

The reserved-resource estimate is $20.01 against the $25 cap. It includes failed launch attempts, data preparation, training and evaluation. Each launch checked the agreed Modal profile achumohith14 before reserving compute. [Modal rates](https://modal.com/pricing)

| Stage | Resource | Sandbox duration | Estimated cost |
| --- | --- | --- | --- |
| Freeze and audit prompts | CPU | 0.57 min | $0.01 |
| Initial dev launch | B200 | 0.26 min | $0.04 |
| Stock teacher and dev reference | B200 | 4.75 min | $0.76 |
| Gate 9b dev reference | B200 | 4.19 min | $0.67 |
| Initial CPU launch | CPU | 0.02 min | $0.00 |
| Initial in-image checks | CPU | 1.66 min | $0.03 |
| Verify mix and pack | CPU | 0.96 min | $0.03 |
| Interrupted SFT run | H200 | 20.05 min | $2.63 |
| Final in-image checks | CPU | 7.35 min | $0.12 |
| Initial SFT dev step 37 | B200 | 4.55 min | $0.73 |
| Initial SFT dev step 74 | B200 | 7.85 min | $1.26 |
| Completed SFT run | H200 | 32.05 min | $4.20 |
| Restarted SFT dev step 37 | B200 | 0.55 min | $0.09 |
| Restarted SFT dev step 74 | B200 | 0.20 min | $0.03 |
| Restarted SFT dev step 111 | B200 | 7.42 min | $1.19 |
| Restarted SFT dev step 148 | B200 | 7.48 min | $1.20 |
| Freeze and export SFT | CPU | 1.40 min | $0.05 |
| Full SFT and general eval | B200 | 19.14 min | $3.06 |
| Initial GRPO CPU checks | CPU | 0.99 min | $0.02 |
| Final GRPO CPU checks | CPU | 0.72 min | $0.01 |
| GRPO loader probe | H200 | 1.37 min | $0.18 |
| Reproduce GRPO loader error | CPU | 1.08 min | $0.02 |
| Initial typed input check | CPU | 0.63 min | $0.01 |
| Verify all typed rollout groups | CPU | 0.77 min | $0.02 |
| Offline GRPO train | H200 | 7.93 min | $1.04 |
| Test typed GRPO input | CPU | 0.78 min | $0.01 |
| GRPO dev step 40 | B200 | 4.58 min | $0.73 |
| Freeze and export GRPO | CPU | 1.34 min | $0.05 |
| Full GRPO and general eval | B200 | 11.52 min | $1.84 |

Ruff and 57 focused Halo CPU tests passed, with 3,862 subtests. The final convention suite reproduced all 23 failures and 19 errors from the unchanged base. The failure identities matched. The optional GRPO path passed 18 focused tests, including 28 subtests. The typed GRPO input and related checks passed 17 in-image tests and 28 subtests.

Saved adapters, frozen selections and the merged inference checkpoints are in the private Modal scratch volume under `/gate9c`. The raw logs and local evidence are in `/tmp/halo-gate9c`.
