# Gate 9a · SOB headroom on Inkling 2 Mini

**GO.** Stock Mini scored 85.18% with thinking OFF and 80.30% with thinking ON on the 500-row text sample. Both pass the 74.5% floor. Style mismatches accounted for 21.3% of OFF and 25.8% of ON text leaf errors. The text result supports testing whether SFT can reduce those mismatches. No training ran.

## Stock baseline

One Modal B200 ran the public three-pass checkpoint thinkingmachines/Inkling-2-Mini at fcd43a4241eb71e9f56f5f4d4bb125438cc613d9. The runtime was vLLM 0.1.dev25855+g7cb5dae22 from the Mini image at amd64 digest sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc. Both modes used the SOB common system and user prompts, greedy selection, the checkpoint's DSpark drafter with seven draft tokens, and a 2,048-token completion cap. JSON grammar was off. [vLLM Mini release](https://vllm.ai/blog/2026-11-20-inkling2-mini) · [SOB prompt](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/sob/common/prompts.py)

ON requests native high effort (0.9). OFF requests zero effort and appends the native final-text opener `<|message_model|><|content_text|>` before generation. This produced no native thinking markers in all 824 OFF completions. The stock template can otherwise emit thinking at zero requested effort. Seconds per item is batch wall time divided by rows. It excludes checkpoint load and warmup. Thinking tokens per item is the arithmetic mean of generated tokens inside native thinking spans. [Pinned Mini template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/chat_template.jinja)

| Split | Thinking | Rows scored / planned | JSON pass | Value accuracy | Perfect response | Seconds/item | Thinking tokens/item |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | OFF | 500 / 500 | 98.86% | 85.18% | 55.26% | 0.039 | 0.0 |
| Text | ON | 500 / 500 | 92.45% | 80.30% | 50.76% | 0.128 | 549.2 |
| Image | OFF | 209 / 209 | 93.19% | 58.22% | 10.30% | 0.100 | 0.0 |
| Image | ON | 209 / 209 | 58.14% | 38.62% | 9.47% | 0.199 | 1170.3 |
| Audio | OFF | 115 / 115 | 82.51% | 19.94% | 0.00% | 0.620 | 0.0 |
| Audio | ON | 115 / 115 | 4.37% | 1.73% | 0.00% | 0.866 | 1982.2 |

All three SOB splits use text input. The image split supplies OCR text from PDFs. The audio split supplies AMI transcripts. Raw images and waveforms are outside this comparison. Mini's public checkpoint accepts text and images. [SOB design](https://interfaze.ai/blog/introducing-structured-output-benchmark) · [Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/)

The comparison uses the official SOB evaluator at `da785a8521c8954283b2989d01e54d80c4e023c6`. Its JSON pass rate is Draft 7 schema compliance after upstream JSON extraction. The upstream serializer reads the release's `ground_truth` field. Value Accuracy is exact leaf-value agreement after the schema and path-coverage gates. Perfect Response is canonical whole-JSON equality. Per-split headline values use the leaderboard weighting, which assigns weights of 1, 2 and 3 to easy, medium and hard schemas. [Evaluator](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/evaluate.py) · [Leaderboard aggregation](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/scripts/build_leaderboard.py)

| Split | Published best Value Accuracy | Model |
| --- | ---: | --- |
| Text | 84.5% | Gemini 3.1 Pro Preview |
| Image | 67.2% | Gemma 4 31B IT |
| Audio | 23.7% | Gemini 2.5 Flash |

The publisher's per-modality table and the pinned scored summaries agree at this precision. The GitHub README lists 85.0% for text and 66.9% for image. Gate 9a uses the requested 74.5% text floor, with below 65% a NO-GO. The leaderboard uses 5,000 text rows and the complete image and audio splits. [Publisher leaderboard](https://interfaze.ai/leaderboards/structured-output-benchmark#by-modality) · [Pinned scores](https://github.com/InterfazeAI/sob/tree/da785a8521c8954283b2989d01e54d80c4e023c6/data/evaluation)

Against the published best, Mini is +0.68 pp OFF and -4.20 pp ON on text, -8.98 and -28.58 pp on image, and -3.76 and -21.97 pp on audio. The text comparison uses one 500-row sample. The leaderboard uses the full 5,000 rows. Image and audio OFF were within 9 points of their leaderboard bests.

The scorer's 95% bootstrap intervals for text Value Accuracy were 82.97%–87.28% OFF, 77.51%–82.80% ON. At the 2,048-token cap, 27 ON text responses, 81 ON image responses and 109 ON audio responses reached the limit. The OFF counts were 0, 4 and 10 respectively.

### Text errors

| Count | OFF | ON |
| --- | ---: | ---: |
| Wrong or other value mismatch | 275 | 236 |
| Format or wording mismatch | 80 | 85 |
| Missing reference leaf | 20 | 9 |
| Total reference leaf errors in parsed objects | 375 | 330 |
| Unparseable or non-object responses | 0 | 27 |
| Extra leaf paths in parsed objects | 69 | 66 |

Of the 80 OFF style mismatches, 11 differed in casing, punctuation or spacing and 69 used equivalent added or omitted words. ON had 18 and 67 respectively. The wording review accepted the same entity or value expressed with a harmless label, abbreviation expansion, article or suffix. Substantive added claims, dropped qualifiers and ambiguous values stayed in the wrong or other bucket. Missing paths include nested array positions. The diagnostic leaves unparseable answers and extra paths outside the reference-leaf denominator. The official scores use the original outputs.

## Exact split membership

Hugging Face dataset revision `c118e38abdef6a8e1beba183405c70b28ff7d5a8` fixes both the files and their row order. The pair of Parquet path and zero-based physical row index identifies every release record. Keep both in any audit because text `record_id` repeats within splits. [Dataset files](https://huggingface.co/datasets/interfaze-ai/sob/tree/c118e38abdef6a8e1beba183405c70b28ff7d5a8)

| Release file | Exact rows | Count | Role |
| --- | --- | ---: | --- |
| `data/test-00000-of-00001.parquet` | 0–4,999 | 5,000 | Official text evaluation |
| `data/train-00000-of-00001.parquet` | 0–17,698 | 17,699 | Non-eval text before overlap filtering |
| `data/validation-00000-of-00001.parquet` | 0–1,965 | 1,966 | Non-eval text before overlap filtering |
| `image/train-00000-of-00001.parquet` | 0–208 | 209 | Official image evaluation |
| `audio/train-00000-of-00001.parquet` | 0–114 | 115 | Official audio evaluation |

The paper counts 25,091 text records, with 5,000 set aside for evaluation. The public release has 24,665 text records and 24,989 records across all modalities. The public complement of the text eval contains 19,665 text rows. The other 426 paper text records have no identifiable rows in the pinned release. [Paper section 3](https://arxiv.org/html/2604.25359v1#A1) · [Dataset card](https://huggingface.co/datasets/interfaze-ai/sob/blob/c118e38abdef6a8e1beba183405c70b28ff7d5a8/README.md)

The released text test has 4,951 unique `record_id`s and 4,886 unique HotpotQA `source_id`s. There is zero cross-split overlap by `record_id` against the text test. There are 340 shared source IDs and exact contexts in train and 34 in validation. Quarantining on source ID or context removes 345 train rows and 34 validation rows. The remaining candidates number 17,354 in train and 1,932 in validation. These counts precede near-duplicate screening.

For training, exclude all 5,324 official eval rows and every non-eval row that shares an eval `record_id`, HotpotQA `source_id`, or exact `context`. Reserve any additional fresh holdout before training and exclude its matching rows using the same checks. Screen for near duplicates against both eval sets before approving the training data. This gate performed no training.

The 500-row sample is `sorted(random.Random(902026).sample(range(5000), 500))` in Python 3.13. It contains 499 distinct record IDs. Both modes use the same rows. The SHA-256 of `json.dumps(indices) + "\n"` is `595057be60fe5fb682db362664d04239488869c0eadbe25998783ac05b467723`. The audit's row-membership TSV has SHA-256 `6b48264672057465da003ee6114d9637bb2260601e85d3a3a32f33fd4e7e8d07`. The source file SHA-256 values below verify the rows used for the audit.

| File | SHA-256 |
| --- | --- |
| Text test | `b86a475557aa65028a0d2c71aac780c8258a2a8cf15cd76e1300d9cc241c81a5` |
| Text train | `c189005c69319e15c63ec2bb27fbf523d04004537d3d7b8e2a79f65a560a7882` |
| Text validation | `287bb57ce1eeb09c89f0520c9991a9cfedf03244c4c030b697047c71031f0837` |
| Image | `170b0f1bc77895abd904a9e437fb9ace456ccad97073e87421ca38423e0292db` |
| Audio | `d068de08f9cec7cd038a97cb9d8604e6df0e8b8bf1ca1eb3d28a1390776cc7f8` |

## Permissions and judging

| Material | Declared licence | Scope |
| --- | --- | --- |
| SOB release and scorer | MIT | Use and modification permitted under MIT with notice retention. Source material keeps its own terms. [Release licence](https://huggingface.co/datasets/interfaze-ai/sob/blob/c118e38abdef6a8e1beba183405c70b28ff7d5a8/LICENSE) · [Scorer licence](https://github.com/InterfazeAI/sob/blob/da785a8521c8954283b2989d01e54d80c4e023c6/LICENSE) |
| HotpotQA | CC BY-SA 4.0 | Keep attribution and satisfy applicable ShareAlike terms when sharing adapted material. [HotpotQA licence](https://hotpotqa.github.io/) |
| olmOCR-bench | ODC-BY 1.0 | This covers database rights. The PDFs can carry separate rights. The card describes research and educational use. [Dataset licence](https://huggingface.co/datasets/allenai/olmOCR-bench/blob/main/README.md#license) · [ODC-BY terms](https://opendatacommons.org/licenses/by/1-0/) |
| AMI Meeting Corpus | CC BY 4.0 | Retain attribution for the corpus and annotations. [AMI licence](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) |

The cited licences contain no blanket prohibition on using eligible HotpotQA-derived text for training. Any reuse remains subject to the underlying terms.

Yes, judges may test fresh SOB-style items that are genuinely held out. The judges choose those items. Halo's post-training track rule states:

> Your training data must not overlap your eval: the judges check for duplicates and test on fresh items.

[Halo README, Tracks](../README.md#tracks)

Competition Terms section 5.1(b) prohibits participants from using or inferring hidden evaluation data. Section 7.2 permits final judging on hidden data. A participant can publish an independently reserved SOB-style eval, with a separate training set. [Competition Terms](https://whitecircle.com/halo/competition/terms.md)

The checkout records a Dec 10 cutoff. The organizer's competition page currently lists Dec 13, and Terms section 4.1 points to that page for the submission deadline. Gate 9a is a private evaluation. [Organizer timeline](https://whitecircle.com/halo/competition#timeline)

## Modal spend

The full run completed 1,648 model calls in 13.31 minutes of sandbox command time. Loading and warming the engine through ready took 8.02 minutes. The highest full-run projection was $2.39, including a prior-attempt allowance. The realized command duration at the conservative list rate plus that allowance is about $2.28. The estimate uses rates before credits. Three earlier startup attempts ended before inference. The successful sandbox had a 1,340-second timeout. [Modal rates](https://modal.com/pricing) · [Sandbox rates](https://modal.com/products/sandboxes)
