# Gate 9d close-out

Checkpoint 74 remains the staged Halo candidate for `ft-inkling`. The frozen SOB leaderboard claim remains **NO-GO**. Its Overall lower bound of 86.70% falls below the required 87.42%. The paired difference versus GPT-5.4 was +0.10 percentage points with a 95% confidence interval of −0.30 to +0.49. That interval includes zero. [Paired results](gate9d-paired.json)

## Final review

Section 7 of [the manifest](../competition/submission.yaml) says "One submission per track is judged for places." It also says "Set final_review: true in that commit: it marks the version you hand in and makes `writeup` required." The commit is the last one at the cutoff on the public branch named in [SUBMISSION.md](../competition/SUBMISSION.md), here `sob`.

The staged manifest correctly uses `final_review: false`. The final competition commit uses `true` once Mohith authorizes final review and the public writeup, X post, dataset, checkpoint, and required verification are complete. The draft writeup address is a placeholder and `finetune.post` is empty. The recorded benchmark is one full greedy evaluation per model. Full three-seed measurements and clean H200 timing remain pending. Mohith still needs to confirm App installation on the public fork. The deadline is December 13, 11:59 PM PT, or December 14, 07:59 UTC. [Final submission rules](../README.md#submit) · [Gate 9d checklist](gate9d.md#submission-checklist)

## Conventions

Both release runs finished with 721 passed, 4 skipped, 23 failed and 19 setup errors. All 42 failing case IDs and their causes reproduced on the clean competition base and on upstream main. The two Gate 9d convention fixes passed both release runs.

The CPU jobs ran `python -m pytest -q -m cpu tests/cpu/conventions --tb=short --junitxml=<file>` in the Halo Hopper image on Modal. The clean upstream job passed the 42 exact case IDs from the release JUnit report to the same pytest command in place of the suite directory. It used a clean detached checkout of `b83f48e1af56386e15018f8d3f797fb7ac3f48d7`. The release jobs started from the exact competition base and applied the Git delta. The resulting tree hashes matched each local commit.

The older Hopper image could not collect current main because its Hub kernel wrapper dependency lacked the expected `forward` attribute. The results below use the compatible runtime. The raw `.log` and `.xml` files are in `/gate9d/closeout/` on the `halo-gate9b-scratch` Modal volume. The handoff report is a documentation-only commit after the full release rerun.

| Run | Commit | Image | Pytest summary | JUnit |
| --- | --- | --- | --- | --- |
| Release, first run | `021a67e3` | hopper-1.3.0 | 23 failed, 721 passed, 4 skipped, 38 warnings, 19 errors, 4141 subtests passed | `release.xml` |
| Release, after writeup edit | `01fd30a7` | hopper-1.3.0 | 23 failed, 721 passed, 4 skipped, 38 warnings, 19 errors, 4141 subtests passed | `final.xml` |
| Clean competition base | `2ffbfc15` | hopper-1.3.0 | 23 failed, 721 passed, 4 skipped, 38 warnings, 19 errors, 4083 subtests passed | `base.xml` |
| Clean upstream main, targeted rerun of all 42 failing case IDs | `b83f48e1` | hopper-1.3.1 | 23 failed, 18 warnings, 19 errors | `upstream-proof.xml` |

**Port allocator.** The sandbox ephemeral port range starts at 16,000. The Halo test allocator requires ports from 20,000 up to that floor. It raises before the affected test or its distributed setup can run. The child-process port test surfaces the same error as a failed subprocess assertion.

**RSS reset.** The test subprocess tries to reset its peak memory measurement through `/proc/self/clear_refs`, which the sandbox lacks.

The test paths below are relative to `tests/cpu/conventions/`.

| Test | Pytest outcome | Cause | Disposition |
| --- | --- | --- | --- |
| `test_first_step_capture.py::test_a_hand_sliced_parameter_is_gathered_over_the_tp_group` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_a_parameter_left_out_of_the_capture_fails_dense_coverage[gpt_oss]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_a_parameter_left_out_of_the_capture_fails_dense_coverage[qwen3_moe]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_a_parameter_without_its_gradient_raises[gpt_oss]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_a_parameter_without_its_gradient_raises[qwen3_moe]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_every_dense_parameter_is_captured_whole_and_no_plain_routed_one[gpt_oss]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_every_dense_parameter_is_captured_whole_and_no_plain_routed_one[qwen3_moe]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_the_captured_gradient_is_the_references[gpt_oss]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_the_captured_gradient_is_the_references[qwen3_moe]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_the_layout_holds_plain_replicas_and_plain_routed_params[gpt_oss]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_capture.py::test_the_layout_holds_plain_replicas_and_plain_routed_params[qwen3_moe]` | Error | Port allocator | Pre-existing on upstream main |
| `test_first_step_checks.py::test_the_recorder_catches_a_backward_through_an_in_place_collective` | Failure | Port allocator | Pre-existing on upstream main |
| `test_gloo_harness.py::test_each_rank_starts_with_torchrun_omp_threads_and_partial_state_keeps_them[caller_export-one_rank]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_gloo_harness.py::test_each_rank_starts_with_torchrun_omp_threads_and_partial_state_keeps_them[caller_export-two_ranks]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_gloo_harness.py::test_each_rank_starts_with_torchrun_omp_threads_and_partial_state_keeps_them[torchrun_default-one_rank]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_gloo_harness.py::test_each_rank_starts_with_torchrun_omp_threads_and_partial_state_keeps_them[torchrun_default-two_ranks]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_gloo_harness.py::test_ranks_waiting_on_a_peer_that_polls_without_end_are_killed_at_the_stall_bound` | Failure | Port allocator | Pre-existing on upstream main |
| `test_gloo_harness.py::test_the_store_outlives_the_first_rank_to_exit` | Failure | Port allocator | Pre-existing on upstream main |
| `test_group_max_abs_diff.py::test_group_max_abs_diff_reads_identity_difference_and_nan` | Failure | Port allocator | Pre-existing on upstream main |
| `test_harness_family_rosters.py::test_a_family_one_tree_lacks_never_reaches_its_families[cp_equivalence-checkout]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_harness_family_rosters.py::test_a_family_one_tree_lacks_never_reaches_its_families[cp_equivalence-head]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_host_peak_rss.py::test_the_peak_follows_an_allocation_and_restarts_on_a_reset` | Failure | RSS reset | Pre-existing on upstream main |
| `test_offline_grpo_oracles.py::test_a_scan_that_raises_on_rank_zero_raises_on_every_rank` | Failure | Port allocator | Pre-existing on upstream main |
| `test_offline_grpo_oracles.py::test_every_rank_collates_rank_zeros_kl_rows` | Failure | Port allocator | Pre-existing on upstream main |
| `test_offline_grpo_oracles.py::test_kl_rows_of_a_tied_moe_clear_on_the_doubled_head_the_check_compares` | Failure | Port allocator | Pre-existing on upstream main |
| `test_port_allocation.py::test_a_listening_port_is_never_handed_out` | Failure | Port allocator | Pre-existing on upstream main |
| `test_port_allocation.py::test_a_port_in_time_wait_is_never_handed_out` | Failure | Port allocator | Pre-existing on upstream main |
| `test_port_allocation.py::test_concurrent_xdist_workers_never_share_a_port` | Failure | Port allocator | Pre-existing on upstream main |
| `test_port_allocation.py::test_ports_lie_below_the_ephemeral_range` | Failure | Port allocator | Pre-existing on upstream main |
| `test_port_allocation.py::test_sessions_that_share_a_pid_draw_apart` | Failure | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_a_dropped_expert_tp_reduce_fails_the_outputs_a_clear_factor_past` | Error | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_a_halved_combine_fails_the_outputs_and_the_gradients_a_clear_factor_past[ep1]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_a_halved_combine_fails_the_outputs_and_the_gradients_a_clear_factor_past[etp2]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_a_step_with_nothing_recorded_or_pinned_fails_by_name` | Error | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_a_token_naming_one_expert_twice_fails_by_name` | Error | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_an_uncompared_router_or_an_expert_zero_on_one_side_fails` | Error | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_the_clean_path_passes_every_routed_check_a_clear_factor_inside[ep1]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_routed_first_step.py::test_the_clean_path_passes_every_routed_check_a_clear_factor_inside[etp2]` | Failure | Port allocator | Pre-existing on upstream main |
| `test_weight_update_checks.py::test_a_healthy_run_steps_every_tensor_and_moves_the_movable_ones` | Error | Port allocator | Pre-existing on upstream main |
| `test_weight_update_checks.py::test_a_zero_learning_rate_fails_the_movable_tensors` | Error | Port allocator | Pre-existing on upstream main |
| `test_weight_update_checks.py::test_norms_the_optimizer_never_steps_fail[no_decay_group_unstepped]` | Error | Port allocator | Pre-existing on upstream main |
| `test_weight_update_checks.py::test_norms_the_optimizer_never_steps_fail[norm_gradients_dropped]` | Error | Port allocator | Pre-existing on upstream main |
| `test_test_conventions.py::test_every_cpu_test_file_ends_in_its_pytest_main_entry` | Pass on rerun | The added reproducibility test used the wrong standalone pytest entry. Commit `4ea37c30` corrected it. | Fixed |
| `test_references_resolve.py::test_every_reference_resolves` | Pass on rerun | The external scorer script reference looked like a Halo-local path. Commit `c18679a5` builds it under the pinned scorer checkout. | Fixed |

## Number audit

The writeup and adapter card label the 36-response evaluation as a pipeline check only. The dataset card makes no evaluation claim. The rows below trace the numerical claims in the three release documents, including version labels and the figures derived from the frozen files. Dataset staging paths are relative to `~/Projects/hf-publishing/gate9d/staging/inkling-mini-sob-gate9c-data/`.

| Number or claim | Gate 9c or Gate 9d source |
| --- | --- |
| Earlier Gate 9b step 232. Stock thought on 50/50 and solved 50/50. Final-only SFT thought on 4/50 and solved 5/50. All 45 misses lacked native thinking. Zero hit the token cap. | [`gate9c-diagnosis.json`](gate9c-diagnosis.json) |
| Checkpoint 74 thought on 49/50 and solved 49/50. Math uses 50 items and MMLU uses 300. | [`gate9c-general.json`](gate9c-general.json) |
| Stock Overall 86.51% [86.02, 86.96], math 50/50 [100.00, 100.00], MMLU 223/300 [69.33, 79.33]. | [`gate9c-sft.json`](gate9c-sft.json) · [`gate9c-general.json`](gate9c-general.json) |
| Final-only SFT Overall 88.10% [87.72, 88.50], math 5/50, MMLU 217/300. | [`gate9c.md`, full official evaluation](gate9c.md#full-official-evaluation) · [`gate9c-general.json`](gate9c-general.json) |
| Checkpoint 74 Overall 87.12% [86.70, 87.51], math 49/50 [94.00, 100.00], MMLU 233/300 [73.00, 82.33]. | [`gate9c-sft.json`](gate9c-sft.json) · [`gate9c-general.json`](gate9c-general.json) |
| Offline GRPO step 40 Overall 87.13% [86.73, 87.54], math 46/50, MMLU 225/300. Three fewer correct math answers than checkpoint 74. Audio Value Accuracy 19.46% versus 20.94%. | [`gate9c-grpo.json`](gate9c-grpo.json) · [`gate9c-general.json`](gate9c-general.json) · [`gate9c-sft.json`](gate9c-sft.json) |
| Stock per-split Value Accuracy and 95% CIs. Text 82.96% [82.21, 83.67], OCR 56.55% [51.89, 60.87], transcripts 20.45% [17.05, 24.05]. | [`gate9c-sft.json`](gate9c-sft.json) · [`gate9c.md`, full official evaluation](gate9c.md#full-official-evaluation) |
| Checkpoint 74 per-split Value Accuracy and 95% CIs. Text 82.36% [81.58, 83.14], OCR 61.61% [57.56, 65.53], transcripts 20.94% [17.22, 24.83]. | [`gate9c-sft.json`](gate9c-sft.json) |
| GPT-5.4 reference 87.02% [86.62, 87.42], paired difference +0.10 points [−0.30, +0.49], 95% confidence levels, frozen threshold 87.42% and observed 86.70% lower bound. | [`gate9c.md`, full official evaluation and decision](gate9c.md#full-official-evaluation) · [`gate9d-paired.json`](gate9d-paired.json) |
| 5,324 official SOB items = 5,000 text + 209 OCR + 115 transcripts. Each historical score uses one full greedy evaluation per model. | [`gate9c-data.json`](gate9c-data.json) · [`gate9c-sft.json`](gate9c-sft.json) · [`gate9d.md`](gate9d.md) |
| 36 pipeline responses = two models × three seeds × six sampled items, two per split. | [`gate9d-smoke.json`](gate9d-smoke.json) |
| Four SFT checkpoints on dev. Checkpoint 74 missed the SOB floor by 0.71 points. GRPO step 40 scored 87.55% and 84/100 on dev and missed both floors. | [`gate9c-selection.json`](gate9c-selection.json) · [`gate9c.md`, checkpoint selection](gate9c.md#training-and-checkpoint-selection) |
| One H200, one epoch, 148 optimizer steps, checkpoint 74, rank 16, alpha 32, zero LoRA dropout, seed 90902, learning rate 0.00005, cosine schedule, 4,096-token sequences. | [`gate9c.md`, training](gate9c.md#training-and-checkpoint-selection) · [Gate 9c recipe](../configs/competition/inkling_mini_sob_lora.yaml) · Gate 9d `reproduction/prepared.tar.gz::recipe.yaml` |
| Three model passes, Halo 1.3.0, and $20.01 estimated Gate 9c cost for work including H200 and B200 use. | [`gate9c-sft.json`](gate9c-sft.json) · [Gate 9d reproduction guide](../competition/SOB_REPRODUCE.md) · [`gate9c.md`, cost ledger](gate9c.md#cost-and-verification) |
| 3,529 exact rows = 1,941 SOB + 1,059 stock traces + 529 OpenAssistant. SOB is 1,744 source-train + 197 source-validation. Earlier final-only recipe also used 529 general rows. | [`gate9c-data.json`](gate9c-data.json) · Gate 9d staged `proof.json` and counts of `source_split` in `train.jsonl` · [`gate9c.md`](gate9c.md) · [Gate 9b source record for the reused 529 chats](gate9b-data.json) |
| 1,440 teacher candidates, 1,440 verified, and 691 arithmetic + 368 other retained traces. | [`gate9c-data.json`](gate9c-data.json) · Gate 9d staged `proof.json` |
| 379 flagged rows excluded. Zero detected overlaps for each of four sets. Near-duplicates use five-word shingles, 90% containment, and eight distinct shingles minimum. | [`gate9c-data.json`](gate9c-data.json) · Gate 9d staged `proof.json` |
| `train.jsonl` SHA-256 `800f160cdd86f3f672545d209691e8f96b4aacf529f855ff1b27eee7624b7d9e`. | [`gate9d.md`, data and release files](gate9d.md#data-and-release-files) · Gate 9d staged `proof.json` |
| Inkling 2 Mini `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, SOB `c118e38abdef6a8e1beba183405c70b28ff7d5a8`, scorer and GPT-5.4 reference archive `da785a8521c8954283b2989d01e54d80c4e023c6`, OpenAssistant OASST1 `fdf72ae0827c1cda404aff25b6603abec9e3399b`, MMLU `c30699e8356da336a370243923dbaf21066bb9fe`. | [`gate9c-data.json`](gate9c-data.json) · [`gate9c-sft.json`](gate9c-sft.json) · [Gate 9c MMLU loader](../scripts/competition/inkling_mini_quality.py) · [Gate 9d reproduction guide](../competition/SOB_REPRODUCE.md) |
| Licence versions CC BY-SA 4.0 for HotpotQA and the compiled release, CC BY 4.0 for AMI, ODC-BY 1.0 for the olmOCR-bench database, Apache-2.0 for stock weights and OASST1. Hosted terms section 3(c) applies to the hosted service. | [`gate9c-data.json`, licence records](gate9c-data.json) · [`gate9d.md`, release terms](gate9d.md#data-and-release-files) · Gate 9d staged dataset `README.md` |

## Publish-stage scan

The final scan covered 21 files and archive members. It found zero references to the excluded project name, zero local home paths, and zero token-format matches. One local path in the publisher verifier was generalized before the final scan.

The email scan matched two examples in one OpenAssistant row of `train.jsonl`. Both use reserved example domains. The exact mix and adapter hashes still match the frozen release. Both publish scripts passed in local verification mode.

The GitHub release files had zero excluded project names, local home paths, or token-format matches. Their email-shaped matches were five organizer contact occurrences in the competition rules and README and four SSH host patterns in the setup script.

Gitleaks reported zero findings in the staged upload files and prepared archive. The release-only history from `base_commit` to `sob-submission` likewise reported zero. The full ancestry scan reported 21 `generic-api-key` pattern matches. The untouched `base_commit` scan reproduced all 21 by rule, path, line and commit. No matched values were inspected or printed. [Gate 9d artifact hashes](gate9d.md#data-and-release-files)

## Publication handoff

Mohith runs these commands, in order, once the public materials are ready. The dataset card declares `cc-by-sa-4.0`. An existing Hub repository retains its visibility after an upload. Set both repositories to public in Hub Settings and remove any access gating before the signed-out checks. [Hugging Face repository settings](https://huggingface.co/docs/hub/repositories-settings)

```bash
cd ~/halo-private
git push public sob-submission:refs/heads/sob
cd ~/Projects/hf-publishing/gate9d
bash publish/publish.sh dataset --publish
bash publish/publish.sh model --publish
```

| Form field | Value | Verify in an incognito window |
| --- | --- | --- |
| Dataset link | [`achu-mohith/inkling-mini-sob-gate9c-data`](https://huggingface.co/datasets/achu-mohith/inkling-mini-sob-gate9c-data) | Card shows CC BY-SA 4.0. Open `train.jsonl`, `proof.json` and the prepared archive file page. |
| Checkpoint link | [`achu-mohith/inkling-mini-sob-checkpoint-74`](https://huggingface.co/achu-mohith/inkling-mini-sob-checkpoint-74) | Open the card, `adapter_config.json` and `adapter_model.safetensors` file page. Confirm the pinned base and checkpoint number. |
| Fork link | [`mohi-devhub/halo/tree/sob`](https://github.com/mohi-devhub/halo/tree/sob) | Confirm branch `sob`, the manifest, submission description, wrapper, and recipe. |
| `eval_command` | `python3 scripts/competition/sob_submission_eval.py --adapter achu-mohith/inkling-mini-sob-checkpoint-74` | Compare it with the public manifest and check that the script is visible. |

Open the public writeup and its X post signed out as well. Set the actual URLs in `writeup` and `finetune.post` on the final commit. The fork exists publicly. The `sob` branch, dataset, adapter, and writeup are unavailable signed out at close-out.
