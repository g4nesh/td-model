# When can one optimizer recipe replace six?

**31 December 2026 · Two A100 SXM 80 GB GPUs · 24 new authors · Two models · Two seeds**

**The answer depends on what the search replaces.** The frozen two-recipe predictor cut measured search time by **54.46% on SwiGLU and 63.57% on GELU** against six recipes. Every selected weight digest and test loss matched. Against the fixed pair it improved test loss in all 96 comparisons but took **25.04% and 2.56% longer**, respectively. The joint 50% claim failed, even with the relaxed loss margin.

The strongest practical candidate was the **first ranked recipe alone**. It returned the same 96 winners as six, including the exact three-checkpoint average chosen in each case. It saved 72.50% and 79.08% of time versus six, and 24.49% and 41.11% versus the fixed pair. This was one of seven diagnostic variants specified before the run. Its performance warrants independent replication.

[Interactive comparison](explorer.html) · [All 960 decisions](matched-searches.csv) · [Results and bounds](matched.json) · [Frozen rankings](selectors.json) · [Independent cost check](independent.json) · [Private archive](https://github.com/g4nesh/td-model/releases/tag/matched-search-2026-12-30)

## What was measured

Each entry below is the average per job over 24 works and two matched seeds. Every arm ran separately on both model families. A positive saving means less GPU time. Training targets count next-byte predictions, including discarded trials. Loss is final test cross-entropy in nats per byte, lower is better. The selected checkpoint goes directly to test. All methods can select raw, two-checkpoint or three-checkpoint weights. Every calibrated method pays for two six-recipe calibration jobs and ranking, spread over 24 subsequent searches within each model and seed campaign.

| 39,987,840 parameters, SwiGLU | GPU seconds | Training targets (M) | Test loss | Time saved vs six | Time saved vs fixed pair |
|---|---:|---:|---:|---:|---:|
| Six with averaging | 117.17 | 12.947 | 1.495394 | — | −174.56% |
| Fixed pair with averaging | 42.67 | 4.683 | 1.531732 | 63.58% | — |
| **Calibrated pair, primary** | **53.36** | **5.898** | **1.495394** | **54.46%** | **−25.04%** |
| Calibrated single | 32.22 | 3.550 | 1.495394 | 72.50% | 24.49% |
| Capped single | 31.09 | 3.413 | 1.495394 | 73.47% | 27.15% |
| Fixed 0.00175 | 22.65 | 2.471 | 1.495394 | 80.67% | 46.92% |
| Fixed 0.00175 at half schedule | 15.37 | 1.638 | 1.515763 | 86.88% | 63.97% |

| 71,253,504 parameters, GELU | GPU seconds | Training targets (M) | Test loss | Time saved vs six | Time saved vs fixed pair |
|---|---:|---:|---:|---:|---:|
| Six with averaging | 193.14 | 17.070 | 1.541733 | — | −181.52% |
| Fixed pair with averaging | 68.61 | 6.007 | 1.580253 | 64.48% | — |
| **Calibrated pair, primary** | **70.37** | **6.250** | **1.541733** | **63.57%** | **−2.56%** |
| Calibrated single | 40.40 | 3.529 | 1.541733 | 79.08% | 41.11% |
| Capped single | 38.93 | 3.393 | 1.541404 | 79.85% | 43.26% |
| Fixed 0.00175 | 37.98 | 3.273 | 1.587778 | 80.34% | 44.64% |
| Fixed 0.00175 at half schedule | 19.40 | 1.638 | 1.683500 | 89.95% | 71.72% |

The [explorer](explorer.html) also covers the capped pair, raw-ranked pair and alternate fixed pair. Capping the GELU single changed two selections. Both improved on test, but the one-sided upper bound was +0.000067 against six. It clears +0.005 and misses the strict zero threshold.

## What the predictor learned

Averaging changed the calibration ranking. For GELU the raw-ranked pair differed across seeds and still contained the winner, but the first raw choice was wrong on one of the two calibrations. On SwiGLU the raw-ranked pair retained the winner but also ran a costly second recipe. It saved 48.41% versus six, short of half. The averaged ranking saved 54.46%.

| Backbone | First ranked in both campaigns | Second choice by repetition | Six-fit validation winners |
|---|---|---|---|
| SwiGLU, width 640, 8 blocks | AdamW, LR 0.00175, decay 0.2 | 0.0031 and 0.0002 | 48/48 at 0.00175 |
| GELU, width 768, 10 blocks | AdamW, LR 0.00075, decay 0.075 | 0.00055 both times | 48/48 at 0.00075 |

A validation-only check of the six-recipe traces helps explain this stability. With raw checkpoints alone, the eventual winning recipe ranked first on 28 of 48 SwiGLU jobs and 10 of 48 GELU jobs. Allowing averaged weights raised both counts to 48. This measures a change in validation rankings. We did not run a separate raw-only deployment control on test.

The first choice captured a stable difference between the two training configurations. Every second choice added cost with no change in the deployed weights. The fixed pair of 0.0002 and 0.0031 omitted both winning recipes. A fixed rate of 0.00175 matched every SwiGLU winner, then lost by 0.046045 nats per byte against six on GELU. Size, depth, nonlinearity and other architectural details changed together, so these comparisons cannot isolate their effects.

This is evidence for calibrating an optimizer menu once and reusing it across similar jobs. The predictor has no within-model variation across books after calibration. A saved default per model could explain the result. The study gives no evidence that the predictor can forecast arbitrary training trajectories, halve the cost of one training run, or outperform an LLM proposing experiments. No LLM was used.

## How hard was the 50% test?

The [plan](../../docs/matched-search.md) and [manifest](matched-freeze.json) set a joint test. For each backbone and reference, compute per-work paired differences after averaging the two seeds. For GPU seconds and training targets, subtract half the reference. For test loss, subtract the full reference. The one-sided 95% upper bound on each mean difference must be at most zero. The calculation uses a paired t approximation with 23 degrees of freedom, conditional on these calibrations. The table shows equivalent upper ratios for cost. A ratio of 0.50 is the limit.

| Primary versus | Time ratio upper | Training ratio upper | Training saved | Train + eval targets saved | Mean loss change | Loss upper | Strict pass |
|---|---:|---:|---:|---:|---:|---:|---|
| SwiGLU, six | 0.4600 | 0.4603 | 54.44% | 54.18% | 0 | 0 | Yes |
| SwiGLU, fixed pair | 1.2783 | 1.2881 | −25.95% | −25.67% | −0.036339 | −0.033973 | No |
| GELU, six | 0.3719 | 0.3738 | 63.39% | 63.24% | 0 | 0 | Yes |
| GELU, fixed pair | 1.0731 | 1.0882 | −4.03% | −3.82% | −0.038519 | −0.035938 | No |

Exactly equal observed losses yield a bound of zero under this rule. This describes the 24 works and cannot rule out a rare failure on a new task. The machine-readable strict field is `primary_pass_zero`. The separate `primary_pass` field permits an upper bound below +0.005 nats per byte.

**Why more accurate ranking alone cannot fix the pair.** For each six-fit job, sum the training lengths of its two cheapest recipes in hindsight. Even allowing a different pair for every book, ignoring quality and charging zero for calibration, this would save at most **45.85%** on SwiGLU and **28.52%** on GELU versus the fixed pair. Those are target-count ceilings for uncapped pairs with the same stopping rule. They say nothing about time for a different implementation. The [checker](../../scripts/check_matched.py) also enumerates all 15 constant pairs within each campaign.

## A narrower use case worth testing prospectively

**Use the first required job as calibration.** Run six there, deploy the validation winner, then use its recipe for the other 23 jobs of the same configuration. We tried each book as the first job in an exploratory [replay](pilot-replay.json). For comparison, we tried all 276 two-book starts too. Each pilot pays its full six-fit cost and provides an actual final model. For the other jobs, a measured one-fit record was used only when its recipe, seed and device exactly matched the replay. No outcome was imputed.

| Policy over 24 jobs per seed | Time saved vs fixed pair | Training saved vs fixed pair | Time saved vs six |
|---|---:|---:|---:|
| One required pilot, SwiGLU | 37.36–40.15% | 37.24–40.09% | 77.18–78.20% |
| One required pilot, GELU | **52.56–54.48%** | **52.67–54.60%** | 83.15–83.83% |
| Two required pilots, SwiGLU | 27.69–32.20% | 27.48–32.07% | 73.66–75.30% |
| Two required pilots, GELU | 41.54–45.25% | 41.53–45.28% | 79.23–80.55% |

These sensitivity ranges vary the pilot set and pool the two matched seeds. They do not quantify sampling uncertainty. Every order recovered every six-fit winner. The GELU one-pilot replay saved 52.33–54.26% including evaluation targets. Its worst paired order leaves just 1.75 seconds per job for additional overhead before the time saving slips below half. The weakest individual seed and order saved only 50.004% of time. The lowest saving across seeds and orders for training plus evaluation targets was 49.76%. The orders reuse measurements and were examined after seeing the main results. They do not supply independent replication or measure a new live routing workflow.

**Next decisive test.** Freeze one required pilot on fresh 24-job GELU campaigns, including the first job, routing, storage and final evaluation in the meter. Compare with both original controls and a fixed 0.00075 rule. Vary data reuse and include new model configurations where the best optimizer may change. Report campaign-level failures as well as mean cost. If the fixed default keeps winning, ship the default for that workload and reserve calibration for new configurations.

## Cost, coverage and reproducibility

* We used 26 new Project Gutenberg books from 26 authors, two for calibration and 24 held out. Each run had 180,000 training bytes, context 64, batch 32 and up to 1,600 updates. A full run consumes 3,276,800 training targets, about 18.2 per training byte. All 78 splits passed the exact 128-byte overlap screen against one another and 363 earlier splits. These are English books in a narrow, high-reuse setting.
* Every 80 updates we checked raw weights and up to two rolling means. Training stopped at two consecutive misses of the best raw validation loss or the policy limit. The selection digest was locked before the final test. All comparisons used matched initializations and sampled training sequences. No failed attempts or missing decisions were recorded.
* The queue ran 960 paid searches plus eight six-fit calibrations, totaling 1,968 full or partial fits, 4,931,420,160 training targets and 1,479,061,504 evaluation targets. Physical calibration runs are counted once here. In the comparison, each calibrated method pays its own full setup. Search time includes input loading, training, discarded fits, averaging, validation, selection, hashing, retention, restoration and test evaluation on a ready device.
* At $4.39 per hour for two A100s the 25,898.624-second telemetry window cost an estimated **$31.58** for all ten arms, preflight profiling, calibration and audit. Each GPU had 1,728 samples, averaging 91.31% and 94.54% utilization. The estimate excludes time outside telemetry, including initial setup and transfer. Allocating active time at half the pod rate, the 96-job totals are $9.08 for six, $3.26 for the fixed pair, $3.62 for the calibrated pair and $2.13 for the calibrated single.
* Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4, BF16 training forward and fused optimizers. Nine staged tests passed on RunPod. All eight model × optimizer × GPU preflights passed with zero tolerance. The final audit checked shared curves, selection hashes, timing and 960 test receipts. Weight tensors lived in GPU memory for selection and scoring. The archive preserves the trained rankings, digests, traces, source data and telemetry. There are no saved per-trial weight binaries.
* On the Mac, both source JSON files and the protocol template passed validation. Pytest passed 1,390 tests with 106 skips and one CPU-count warning. Unittest ran 511 with 28 skips. These suites overlap.
* The [frozen implementation](https://github.com/g4nesh/td-model/commit/77b39520d210d2f7e3dc78cc2e07e95b3f025055) predates calibration. The [snapshot](../../catalog/artifact_snapshots/matched-search-2026-12-30.json) contains 2,126 files. The same ledger was verified on RunPod and on the Mac. [Release receipt](../../catalog/artifact_snapshots/matched-search-2026-12-30.published.json) · [Decision log](decisions.md)

From a checkout, verify the exported arithmetic without PyTorch or the archive.

```sh
python3 scripts/check_matched.py
```

With the private snapshot restored, reproduce the full audit and diagnostics.

```sh
.venv/bin/python -B -m scripts.matched_transport verify
.venv/bin/python -B -m scripts.matched_report --pod-usd-per-hour 4.39
.venv/bin/python -B scripts/check_matched.py --receipts runs/matched-2026-12-30
.venv/bin/python -B -m scripts.matched_pilot
.venv/bin/python -B -m scripts.matched_explorer
```
