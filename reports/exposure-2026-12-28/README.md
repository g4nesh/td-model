# When a slower learning rate deserves a second look

[Study plan](../../docs/exposure-search.md) · [Frozen inputs](freeze.json) · [All decisions](decisions.csv) · [Choice hashes](choices.json) · [Cost audit](deployment-budget.json) · [Paper](../../paper/main.tex)

**The primary split predictor helped most when the agent saw very little text.** With 60,000 training bytes, split reduced fresh test loss relative to Qwen ranking on every book, averaging 0.44677 nats per byte. At 180,000 and 540,000 bytes the mean advantage disappeared. The fixed grid had lower mean test loss than split at all three sizes.

**The deployment budget failed.** All 1,152 searches fit under the two search limits. Of 203 unique retraining and test jobs, 153 exceeded the separate 75-second allowance. Only 301 of 1,152 decisions met every limit. The results below include every deployment and actual time charged, including overruns. No policies are certified here as superior under equal end-to-end compute.

## What was measured

- Six [new works](../../catalog/exposure-text-20261228/sources.json) in six languages, three nested training sizes and two paired seed replicates gave 36 search contexts. Planned targets per training byte were 54.61, 18.20 and 6.07, sampled with replacement. Validation and test text stayed fixed. Text content and sampled positions change with size. Each replicate always used the same GPU, confounding seed and device.
- All 24 rates per context were trained to completion to audit the replay. The 1,825,280-parameter causal mixer trained for 6,400 updates of 512 byte targets. Strategies could use only the probes they funded. For each combination of context and selected rate, a model was retrained on a fresh seed after decisions were sealed. Identical selections shared the same observed loss, with full costs charged separately.
- The primary rule was `reversal_split`. The designated challenger `split_low_reuse` protected the lowest proposed rate at 32 or more targets per byte. This triggered only at 60k. The other new variants were exploratory. [Selector code](../../scripts/exposure_select.py) gives the full rules. `rp_local` uses historical groups without forcing the highest rate into the pair. The earlier `split_rank_primary` uses the **forced-high** selector. Its test loss cannot stand in for the new unforced blend.
- We average the two seeds and relevant sizes within each book, then give books equal weight. The primary unit is a book, with six independent works. Intervals are descriptive paired book bootstraps with 20,000 resamples and seed 281201. There is no adjustment for selecting among 32 strategies.

## Paired findings

Each row gives first method minus second in test nats per byte. Negative values favor the first. The last column removes each book in turn and reports the range of resulting means.

| Contrast | Mean difference | 95% interval | Wins / ties / losses | Leave one out |
|---|---:|---:|---:|---:|
| Split minus Qwen ranking, 60k | −0.44677 | [−0.77479, −0.17229] | 6 / 0 / 0 | [−0.53093, −0.29979] |
| Split minus Qwen ranking, 180k | +0.00847 | [−0.02990, +0.05695] | 2 / 2 / 2 | [−0.01295, +0.02212] |
| Split minus Qwen ranking, 540k | +0.00366 | [−0.00327, +0.01242] | 3 / 1 / 2 | [−0.00022, +0.00567] |
| Split minus Qwen ranking, pooled | −0.14488 | [−0.24648, −0.05667] | 6 / 0 / 0 | [−0.17206, −0.10236] |
| Split minus finish-all, pooled | −0.06830 | [−0.20124, +0.01414] | 4 / 0 / 2 | [−0.08950, −0.00401] |
| Split minus grid, pooled | +0.01162 | [−0.00697, +0.03077] | 2 / 0 / 4 | [+0.00480, +0.01788] |
| Guarded split minus split, 60k | −0.01845 | [−0.03662, −0.00296] | 3 / 3 / 0 | [−0.02213, −0.01123] |
| Local retrieval minus grid, pooled | −0.00540 | [−0.01871, +0.01423] | 4 / 0 / 2 | [−0.01451, −0.00237] |

Split's difference from Qwen ranking moved by −0.45043 from 540k to 60k (95% interval [−0.77262, −0.17616]). The change favored split in every book. The reduction in Qwen tokens was 80.9% pooled but estimated spending increased 0.4%. At 60k, guarding the lowest rate led to the same final choice as local retrieval in all 12 contexts. Retrieval's strongest grid comparison came at 180k with five book wins and mean difference −0.02228. This is a follow-up hypothesis given the many comparisons.

## All 32 strategies

Loss is fresh test nats per byte. The pooled column averages all three sizes. Tokens are mean Qwen input plus output per search. USD is the estimated mean cost per context including final fit and test. Pass counts the contexts out of 36 satisfying both search caps and the deployment reserve. Rows are sorted after observing results.

| Policy | 60k | 180k | 540k | Pooled | Tokens | USD | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rp_local` | 2.04095 | 1.81844 | 1.66932 | 1.84290 | 1,773 | 0.37809 | 10 |
| `rp_vote` | 2.04636 | 1.81763 | 1.67380 | 1.84593 | 1,773 | 0.37694 | 11 |
| `rp_local_hedge` | 2.04893 | 1.81671 | 1.67234 | 1.84599 | 1,754 | 0.37377 | 12 |
| `rp_paired` | 2.04095 | 1.81832 | 1.67947 | 1.84625 | 1,773 | 0.37671 | 12 |
| `high_recipe` | 2.05759 | 1.81683 | 1.66729 | 1.84723 | 1,986 | 0.36441 | 8 |
| `extremes` | 2.05759 | 1.81683 | 1.66856 | 1.84766 | 2,005 | 0.36682 | 9 |
| `split_low` | 2.04095 | 1.82294 | 1.67908 | 1.84766 | 1,773 | 0.37862 | 11 |
| `split_gap_double` | 2.04095 | 1.81844 | 1.68549 | 1.84829 | 1,773 | 0.37986 | 11 |
| `grid` | 2.03665 | 1.84072 | 1.66754 | 1.84830 | 0 | 0.33147 | 11 |
| `split_gap_guard` | 2.05222 | 1.81982 | 1.67415 | 1.84873 | 1,773 | 0.37732 | 11 |
| `split_gap_three_halves` | 2.05299 | 1.81821 | 1.67870 | 1.84997 | 1,773 | 0.37823 | 11 |
| `traj_progress` | 2.05618 | 1.81848 | 1.68609 | 1.85358 | 1,773 | 0.37666 | 12 |
| `split_low_reuse` | 2.04095 | 1.84774 | 1.67262 | 1.85377 | 1,773 | 0.37767 | 11 |
| `split_rank_primary` | 2.06797 | 1.82712 | 1.67111 | 1.85540 | 1,773 | 0.37968 | 10 |
| `high_rp_local` | 2.09092 | 1.81757 | 1.66701 | 1.85850 | 1,753 | 0.37450 | 9 |
| `gap_ratio` | 2.08526 | 1.82079 | 1.66956 | 1.85854 | 1,773 | 0.37892 | 7 |
| `reversal_split` | 2.05939 | 1.84774 | 1.67262 | 1.85992 | 1,773 | 0.37910 | 9 |
| `split_rank_qwen75` | 2.09687 | 1.84130 | 1.67065 | 1.86961 | 9,099 | 0.37091 | 8 |
| `early_low_reuse` | 2.09092 | 1.85825 | 1.66834 | 1.87250 | 1,754 | 0.37387 | 10 |
| `rp_local_curves` | 2.15205 | 1.81893 | 1.66949 | 1.88016 | 1,773 | 0.37950 | 8 |
| `traj_blend` | 2.13507 | 1.84146 | 1.67315 | 1.88322 | 1,773 | 0.38055 | 8 |
| `fusion75_traj_progress` | 2.12647 | 1.85501 | 1.68348 | 1.88832 | 9,295 | 0.37401 | 14 |
| `fusion75_gap_ratio` | 2.17916 | 1.82079 | 1.66883 | 1.88959 | 9,192 | 0.37458 | 7 |
| `qwen_direct` | 2.18006 | 1.88279 | 1.67437 | 1.91241 | 1,892 | 0.35725 | 7 |
| `split_rank_qwen` | 2.24406 | 1.86522 | 1.67124 | 1.92684 | 9,287 | 0.37858 | 7 |
| `all` | 2.29038 | 1.82421 | 1.67005 | 1.92821 | 751 | 0.30572 | 11 |
| `rank50_rp_local` | 2.26520 | 1.87557 | 1.66749 | 1.93609 | 9,285 | 0.37942 | 6 |
| `early` | 2.46653 | 1.85825 | 1.66834 | 1.99771 | 1,753 | 0.37536 | 8 |
| `qwen` | 2.50617 | 1.83928 | 1.66896 | 2.00480 | 9,284 | 0.37750 | 7 |
| `split_gap_half` | 2.50452 | 1.85782 | 1.67076 | 2.01103 | 1,754 | 0.37435 | 7 |
| `halving` | 2.49855 | 1.87421 | 1.66867 | 2.01381 | 1,753 | 0.37584 | 8 |
| `split_train_only` | 2.50797 | 1.87736 | 1.67319 | 2.01951 | 1,753 | 0.37392 | 10 |

## First-round diagnostic

All agents received the same four proposed rates within a context. The [compact replay](first-round.json) stores the proposal indices and the full validation losses in ascending learning-rate order, with each ranking expressed as positions in that sorted list. The [verification script](verify.py) combines the two frozen rankings without consulting final validation or test. Ties in mean rank favor the better worst rank and then the lower rate. This rule was evaluated retrospectively, after the underlying experiment.

Retrieval and split selected identical finalist pairs in 23 of 36 first rounds. One or both kept the eventual winner in 31. Retrieval alone kept it 28 times, the equal blend 25, split 25 and Qwen 15. Mean regret for those methods was 0.00293, 0.00691, 0.00736 and 0.10638 respectively, measured against the best final validation loss among the four offers. These counts do not measure deployment performance. Changing a promoted pair can alter later Qwen proposals, so the new blend requires an independent full search.

## Compute and coverage

The cap was 39,321,600 training targets and 600 warm single-A100 seconds per context, with only fully funded rounds included. The maxima were 31,457,280 and 599.90846. The grid finished four or eight trials in blocks of four. A sequential grid can use the remainder more finely. The deployment maximum was 82.85255 seconds. Across strategies, 71 rows exceeded 675 total seconds. Unspent search time cannot pay for the separately capped deployment. Just four contexts passed for both split and Qwen ranking, so restricting the analysis to these would select by runtime.

Replay prices are (funded training, evaluation, checkpoint overhead, numerical selection, Qwen inference, fresh fit and test seconds) × 4.39 / 7,200 USD. The shared physical audit involved 864 experiments, 203 separate fresh fits and 3,132 distinct Qwen3-32B calls (2,104,800 input and 11,556 output tokens). The first search started at 05:04:54 UTC on December 28 and the last deployment ended at 22:27:10 UTC, 62,536 seconds later. At $4.39 per pod-hour this window cost approximately $76.26 including idle time. Provisioning, prior history and later archival are outside the estimate. Summing per-policy costs would count shared work many times.

The archived preflight receipts for both A100-SXM4-80GB GPUs passed unchanged restoration and sibling isolation at zero tolerance. They record Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4, FP32, TF32 disabled and fused AdamW. The [queue log](reuse-queue.log) preserves the original interleaved worker messages. The ledger and timestamped machine receipts determine the counts.

## Reproduction and provenance

The [receipt](receipt.json) records the original results ZIP digest, selected member hashes, original summary metadata and the derived first-round digest. The raw archive manifest covers 8,013 files including 1,081 checkpoints. The study freeze names source `8356c00f87123e441757e260b3d030a130508d49` and Qwen revision `9216db5781bf21249d130ec9da846c4624c16137`. The [original aggregation code](provenance/report_exposure.py) is preserved byte for byte. The follow-up verifier checks exact planned seeds for every row, including overruns. The three null sections of the receipt are regenerated from decisions, restoring the original summary byte for byte (SHA256 `7210b3244e4a64b1de2140b06617b4adff04422ed4806b19893d9a271732ffce`).

From the repository root with the project environment, run these checks without a GPU or checkpoint download.

```sh
PYTHONPATH=. .venv/bin/python reports/exposure-2026-12-28/verify.py --paper
PYTHONPATH=. .venv/bin/python catalog/exposure-text-20261228/audit.py
.venv/bin/python -m pytest tests/test_exposure_text.py tests/test_exposure_stats.py tests/test_exposure_select.py
```

To audit raw evidence as well, supply the directory containing the original 14 compressed parts and the file manifest. The audit streams the parts, checks file names, sizes and SHA256s, binds all rates to validation traces and test receipts, verifies the recorded physical costs and regenerates the first-round rankings. Checkpoints are never deserialized or extracted.

```sh
PYTHONPATH=. .venv/bin/python reports/exposure-2026-12-28/audit_archive.py .artifacts/exposure-2026-12-28
```
