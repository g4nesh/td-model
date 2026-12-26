# Can a training forecast survive a change of architecture or size?

[Explore every run offline](replay.html) · [All 15 methods in CSV](methods.csv) · [Design and replay instructions](../../docs/architecture-study.md) · [Verified private snapshot](https://github.com/g4nesh/td-model/releases/tag/architecture-study-2026-12-26)

**Three completed reference runs per model and schedule made endpoint prediction useful in this small study.** The frozen small Transformer predictor missed every changed model's final byte perplexity by more than 5%. Interpolating the reference curves hit 44 of 48 endpoints, but only 13 of 48 entire trajectories. The references supply real outcomes from each new model. Generalization to an unseen architecture without those outcomes remains unsolved.

## A single forecast at step 40 of 800

On December 26 we ran four models on two A100s. The 136,960-parameter Transformer was the original model family and size. The larger Transformer increased the count by 13.8×. A gated recurrent unit (GRU) language model changed the architecture, with a parameter count within 0.40% of each corresponding Transformer. Larger models are wider and deeper. All used the same training text, optimizer settings, 512 training byte targets per update and 2,048 fixed WikiText-2 validation byte targets per evaluation.

Each row below contains 16 fresh targets, crossing four new peak learning rates, flat and cosine schedules, and two seeds. The schedules share a warmup. We allowed at most four loss measurements (steps 0, 8, 20, 40), then froze the 19 forecasts for steps 80 through 800 in increments of 40. Each method saw only its permitted inputs. No forecast was revised mid-run.

Trajectory MAE averages absolute validation log-loss error in nats per byte, equally over runs and queries. Lower is better. A hit requires `abs(exp(predicted_loss - actual_loss) - 1) <= 0.05`. An entire curve must pass at all 19 queries.

| Target | Anchor MAE | Frozen blend MAE | Blend change in error | Blend recipe wins | Matched references MAE | Reference endpoint hits | Reference entire curves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Transformer, 136,960 | .01356 | .01469 | +8.3% | 1/4 | .01806 | 16/16 | 2/16 |
| Larger Transformer, 1,890,432 | .24321 | .18451 | −24.1% | 4/4 | .01980 | 16/16 | 11/16 |
| New GRU, 136,416 | .19715 | .19594 | −0.6% | 3/4 | .03281 | 16/16 | 2/16 |
| Larger GRU, 1,894,320 | .26451 | .25596 | −3.2% | 3/4 | .05658 | 12/16 | 0/16 |

The primary comparison was the frozen 50/50 blend of a historical curve and schedule-aware power law against a cumulative learning-rate anchor. Both come from the [previous pilot](../horizon-pilot-2026-12-26/README.md). On the control, the blend hit 14/16 endpoints and 10/16 whole curves. A simple interpolation across 40 prior small Transformer histories hit 16/16 and 14/16. On the larger Transformer the blend beat the anchor consistently, yet remained too inaccurate to meet the target. Across all 48 changed models it predicted **too high a final loss every time**.

The second preselected comparison, matched interpolation against the blend, won all four rate groups in each changed cell and one of four in the control. The [detailed metrics](metrics.json) include schedule splits, per-query errors, 1%, 2% and 5% hits and all 256 with-replacement resamples of the four rate groups. For the joint shift, the blend's absolute MAE gain over the anchor was .00855 (descriptive 95% interval .00246 to .01465). Matched interpolation gained .19938 over the blend (.18946 to .20754). Four distinct rate groups limit inference. The 64 targets, repeated queries and reused seeds are correlated.

## What extra information bought us

This summary pools **only the three changed cells**. Rankings beyond the two declared contrasts are exploratory.

| Forecast | Extra completed curves per target model and schedule | Trajectory MAE | Final MAE | Final hits | Entire curves |
|---|---:|---:|---:|---:|---:|
| Cumulative LR anchor | 0 | .23496 | .30591 | 0/48 | 0/48 |
| Frozen blend | 0 | .21214 | .27054 | 0/48 | 0/48 |
| Ridge using recipe and early loss | 0 | .18022 | .19381 | 4/48 | 0/48 |
| Correct historical forecast using middle rate | 1 | .07520 | .05806 | 24/48 | 2/48 |
| Interpolate matching curves | 3 | **.03640** | **.02158** | **44/48** | 13/48 |
| Interpolate corrections to historical curves | 3 | .03900 | .02398 | **44/48** | **15/48** |
| Rescale matching curves by early loss | 3 | .06678 | .05070 | 22/48 | 9/48 |

The reference method interpolates validation losses at each step between neighboring log learning rates. It needs no target prefix. Its three rates (.0003, .0009, .0027) bracket all four evaluation rates (.00042, .00068, .00135, .0021). It used 24 separate full training runs across all four cells and both schedules, 18 for the three changed cells. This is interpolation within a known range. The gain includes that extra information and compute. The one-reference correction also changes the formula, so the table cannot isolate the effect of the number of references alone.

A separate [exploratory analysis](composition.json) withheld all references from one architecture-size combination at a time. For the large GRU, using small GRUs gave .14030 trajectory MAE, versus .22599 using large Transformers. Adding the Transformer size difference to the small GRU curve made it worse (.27937). Simply multiplying by the Transformer size ratio in loss gave .26932. The dominant size effect depends on architecture here. This analysis used only other cells' calibration histories. It was added after target training resumed and sits outside the original lock.

## Why the large GRU is hard

The frozen blend predicted the loss drop too early, then flattened too soon. At 20% its mean prediction was 2.645 versus 3.098 observed. At the endpoint it predicted 2.422 versus 2.123. Its overall signed bias of just .0031 hides these opposite errors.

Even with matched references, 66.5% of squared error came from the five queries between 25% and 45% training. MAE peaked at .1330 at 35% and fell to .0333 by the end. Comparing linearly interpolated first crossings of 3 nats against the mean of each observed seed pair, the reference method crossed 42–48 steps early at the two lower rates and 20–25 steps late at the higher rates.

**The two seeds sometimes need different forecasts.** Open the replay, select `gru_large`, cosine, `donor_curve` and compare the two r2 runs at learning rate .00135. Their step-40 validation losses differed by .00516. They crossed 3 nats around steps 144 and 223, and differed by .33639 at step 280. This timing analysis was chosen after seeing the curves.

For each pair, one common prediction can satisfy both 5% bands at a query only if their absolute loss gap is at most `log(1.05 / .95)`. All eight large-GRU pairs exceeded this at some point. None did so at the endpoint. Even with hindsight the smallest possible MAE of a shared curve on these observations was .02929, half the mean absolute seed gap. The actual .05658 leaves room for better interpolation. Splitting squared error around the pair means assigns 63.7% to missed pair means and 36.3% to within-pair spread. These are observed two-seed diagnostics, with no universal noise floor implied.

## The next test

In a [retrospective check](seed-pairs.json), the ordering of large-GRU seeds at 5%, 10%, 15% and 20% agreed with their later ordering in 52, 52, 112 and 102 of 128 comparisons respectively. Each number reuses eight pairs over the same 16 queries from 25% through 100%. The larger Transformer had only 72/128 agreements at 15%. An improved ordering alone does not demonstrate accurate forecasts.

Test **one forecast per run at a fixed 15% cutoff** against 5% and 20% controls on fresh learning rates and seeds. Give all methods the same reference budget and score the common 25–100% window. Compare direct interpolation, a time shift estimated from the prefix, and the same timing model with gradient and Adam statistics. Repeat calibration seeds to measure uncertainty in the reference curves. Reserve a third architecture and a size beyond 1.9M for testing after method selection. Report endpoint and all-point hits separately, including calibration cost. This pilot does not measure KL divergence, transfer to a new dataset, large language model performance or net compute savings.

## Provenance and compute

- [Design](../../docs/architecture-study.md), [lock](lock.json) and [manifest](manifest.json) at commit `3442adc`. 960 trajectories and 18,240 scalar predictions were sealed at 20:34:35 UTC. The earliest continuation began 40.17 seconds later. The source hashes include all 14 bound modules and the prior predictor. [Prediction replay](model-replay.json) reproduced all 960 to maximum absolute difference 1.34e−15 or less.
- [Collection audit](collection-audit.json) and [scoring audit](audit.json) passed. Commit `e42862d` added verification and the exploratory missing-cell analysis. Four 200-step restoration profiles were excluded from fitting and scoring. The 156 stage attempts completed with 184 checkpoint files, no failed or censored attempts, and no target exclusions. The preliminary GRU count plan was corrected before collection. Both plans were preserved.
- Two NVIDIA A100-SXM4-80GB GPUs shared four workers. Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4 and scikit-learn 1.10.0. Restoration and sibling isolation passed on both GPUs, and all four model profiles matched uninterrupted training. The GPU test subset passed 17 tests. The local check ran 365 passing pytest tests, 22 skips and 77 passing unittest tests. The offline rendering logic was exercised for all 960 trajectories.
- From the first profile at 20:31:19 to the last result at 20:40:10 UTC, the panel spanned 531 seconds. The 1,793 summed worker-seconds include overlapping workers, I/O and profile replay. Targets used 51,200 optimizer updates and calibration used 19,200. Forecast issuance took 2.60 seconds. These timings exclude setup, archive transfer and idle time. The pod was stopped around 21:38 UTC, about 58 minutes after training ended. At the displayed $4.39/hour that gap corresponds to approximately $4.25, an estimate rather than a billing receipt.
- [Pod file hashes](pod-files.sha256) cover the corrected 521 files from the GPU host. The [snapshot](../../catalog/artifact_snapshots/architecture-study-2026-12-26.json) includes those, eight preflight files and one locally created exploratory prediction file. [GitHub verified 33 assets](../../catalog/artifact_snapshots/architecture-study-2026-12-26.published.json). A [fresh download](../../catalog/artifact_snapshots/architecture-study-2026-12-26.verified.json) matched 530 local files and 2,251,120,724 uncompressed bytes.
