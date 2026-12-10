# Preserving thinking in Inkling 2 Mini while training for JSON

Team lead: @mohi-devhub

Built for the White Circle Halo Competition. The submission model was trained with Halo.

## Thinking stopped appearing after JSON fine-tuning

Stock Inkling 2 Mini emitted a native thinking block on all 50 locked math items when asked to think. Our final-only fine-tune emitted one on 4 of 50. It answered 5 items correctly, down from 50 for stock. That run used thinking-off SOB examples and 529 final-only general conversations. All 45 misses lacked a thinking block, and none hit the token cap. The archived log cannot distinguish format errors from arithmetic errors within those misses. [Diagnosis](../reports/gate9c-diagnosis.json)

## Train both modes in the same run

We used rank-16 attention LoRA in Halo on one H200. The 3,529-row mix had 1,941 SOB items with thinking off, 1,059 thinking-on traces from the stock checkpoint, and 529 OpenAssistant conversations. The stock model answered original arithmetic and reasoning prompts. We checked the final integer and replayed each native thinking and answer block token for token before retaining a trace. The source-ID, normalized-hash, and five-word near-duplicate checks found zero overlaps with the official evaluations or either development set. [Dataset and overlap proof](../reports/gate9c-data.json)

The recipe ran for 148 optimizer steps at a learning rate of 0.00005. Checkpoint 74 is the adapter from the middle of that run. We scored four SFT checkpoints on held-out SOB and math dev. None passed both frozen development floors. Checkpoint 74 missed the SOB dev floor by 0.71 percentage points. The prespecified closest-shortfall rule selected checkpoint 74 for diagnosis, and we froze it before scoring the official test. [Recipe](../configs/competition/inkling_mini_sob_lora.yaml) · [Checkpoint selection](../reports/gate9c-selection.json)

## Full official results

SOB uses 5,324 items with thinking off. Its OCR and meeting transcript splits provide text inputs. The confidence intervals resample items within split and recompute Overall. The general checks use the same 300 MMLU questions and 50 math items at high effort. [Official SOB scorer](https://github.com/InterfazeAI/sob/tree/da785a8521c8954283b2989d01e54d80c4e023c6) · [Measured results](../reports/gate9c.md#full-official-evaluation)

| Model | SOB Overall | 95% CI | Math ON | MMLU ON |
| --- | ---: | ---: | ---: | ---: |
| Stock Mini | 86.51% | 86.02–86.96% | 50/50 | 223/300 |
| Final-only SFT, step 232 | 88.10% | 87.72–88.50% | 5/50 | 217/300 |
| Mixed-mode SFT, step 74 | 87.12% | 86.70–87.51% | 49/50 | 233/300 |
| Mixed-mode SFT plus offline GRPO, step 40 | 87.13% | 86.73–87.54% | 46/50 | 225/300 |
| GPT-5.4 published SOB reference | 87.02% | 86.62–87.42% | | |

Checkpoint 74 was statistically tied with the best published SOB score in the frozen comparison. The paired Overall difference versus GPT-5.4 was +0.10 points with a 95% interval of −0.30 to +0.49 points. The interval includes zero. The frozen leaderboard claim remains NO-GO because checkpoint 74's lower bound of 86.70% falls 0.72 percentage points below GPT-5.4's upper bound of 87.42%. The Halo entry uses checkpoint 74 for the measured recovery of thinking and the comparison with stock. [Published leaderboard](https://interfaze.ai/leaderboards/structured-output-benchmark) · [Paired comparison](../reports/gate9d-paired.json) · [Bootstrap bounds](../reports/gate9c-sft.json)

Offline GRPO step 40 failed both dev floors with 87.55% SOB Overall and 84/100 math. On the official tests it recovered three fewer math answers than the SFT adapter and scored 19.46% versus 20.94% on audio Value Accuracy. Its Overall interval overlaps the SFT interval. [GRPO evidence](../reports/gate9c.md#general-checks)

## Repeated measurements

One Modal B200 ran stock Mini and checkpoint 74 on the same 5,324 official items at each seed. Every run used greedy decoding with thinking off, three model passes, and a 2,048-token cap.

| Measurement | Stock Mini Overall | Checkpoint 74 Overall |
| --- | ---: | ---: |
| Historical full run | 86.5083% | 87.1159% |
| Seed 902027 | 86.6483% | 87.0633% |
| Seed 902028 | 86.6301% | 87.0774% |
| Seed 902029 | 86.6251% | 87.1095% |
| Three-seed mean | 86.6345% | 87.0834% |

The repeat means differed from the historical runs by +0.1262 points for stock and -0.0325 points for checkpoint 74. Both differences are within 0.3 points, so the manifest uses the historical scores. [Repeat evidence](../reports/gate9d-repeats.json)

## Reproduce the result

Run the original 148-step recipe and evaluate its saved `checkpoint-74`. The submission evaluator loads stock Mini and the adapter, runs the official scorer, and records each seed separately. The historical figures come from one full greedy evaluation of each model. The separate 36-response run checked the evaluation pipeline only. [Pipeline check](../reports/gate9d-smoke.json) · [Training and evaluation commands](SOB_REPRODUCE.md) · [Manifest](submission.yaml)

## Sources and versions

| Material | Version and licence | Use |
| --- | --- | --- |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache-2.0 and publisher Model AUP | Base and self-hosted teacher |
| [SOB dataset](https://huggingface.co/datasets/interfaze-ai/sob/tree/c118e38abdef6a8e1beba183405c70b28ff7d5a8) and [scorer](https://github.com/InterfazeAI/sob/tree/da785a8521c8954283b2989d01e54d80c4e023c6) | Dataset `c118e38`, scorer `da785a8`, MIT for the release and code with upstream data terms retained | Screened text training rows and official evaluation |
| [HotpotQA](https://hotpotqa.github.io/) | Text passages in pinned SOB `c118e38`, CC BY-SA 4.0 | Text training and evaluation. SOB identifies the source and does not pin a separate upstream checkout. |
| [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) | OCR contexts in pinned SOB `c118e38`, ODC-BY 1.0 database rights and source document rights | Evaluation only |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) | Transcripts in pinned SOB `c118e38`, CC BY 4.0 | Evaluation only |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) | `fdf72ae0827c1cda404aff25b6603abec9e3399b`, Apache-2.0 | General chat rows |
| [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) | `c30699e8356da336a370243923dbaf21066bb9fe`, MIT | General evaluation only |
| [GPT-5.4 SOB reference](https://github.com/InterfazeAI/sob/tree/da785a8521c8954283b2989d01e54d80c4e023c6/data/evaluation/text/openai-gpt-5-4) | Archived `openai-gpt-5-4` results in scorer revision `da785a8`, API build unspecified | Published comparator only |

## Platforms used

| Platform | What ran there | How much |
| --- | --- | --- |
| Halo | Mixed-mode attention LoRA SFT and an offline GRPO follow-up | 148 SFT optimizer steps on one H200. The released adapter is checkpoint 74. The offline GRPO comparison used step 40. |
| Modal | H200 training, B200 stock-teacher generation, rollout collection, development and official evaluations, and CPU data preparation and checks | About $20.01 for Gate 9c, including retries, and $1.80 for Gate 9d staging and pipeline verification. The full three-seed job and setup attempt cost about $6.39 at list rates. |
| Hugging Face | Pinned base and source data downloads, plus release repositories | Training dataset, adapter, and static writeup Space. |

[Gate 9c cost ledger](../reports/gate9c.md#cost-and-verification) · [Gate 9d verification](../reports/gate9d.md#verification)
