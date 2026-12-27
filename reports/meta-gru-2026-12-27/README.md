# Can the first 20% predict the remaining 80%?

[Interactive replay](replay.html) · [All 2,304 scores](scores.csv) · [Frozen plan](plan.json) · [Reproduction guide](../../docs/meta-gru.md) · [Run the predictor](../../scripts/forecast_gru20.py)

**The frozen model cut average trajectory error by 5.6% on 96 fresh runs. Almost all the gain was in the first five predictions.** At step 800 it beat the reference by just 0.00009 nats per byte. The reference itself already predicted 88 of 96 final perplexities within 5%. The frozen model got 87 right and stayed within 5% at *every* future measurement on only 9 runs.

The observed error in timing the rapid loss decline fell by just 2.5 steps. We still cannot reliably forecast a particular seed's final loss or substitute this model for completing training.

![Mean absolute forecast error by step and paired gain by learning rate](gains.svg)

## The prospective test

We reused the [published loss-only coefficients](../transition-gru-2026-12-26/centered.json) without refitting them. The new runs have 12 unseen peak learning rates, four fresh seeds per rate and two schedules with a common warmup. They share the original 1.89M-parameter GRU, WikiText-2 byte corpus, validation slice, AdamW setup and 800-step budget. There are 48 distinct initializations and 12 rate groups, each with eight runs. These are new training trajectories within a known model family.

At step 160 every method issued one forecast for steps 200 to 800 in increments of 40. The baseline interpolates the mean historical curve by log learning rate within each schedule. The frozen model shifts that curve in time using the five validation losses up to step 160. The primary score averages absolute validation NLL errors equally across the 16 steps and across rate groups. Lower is better.

| Prespecified comparison | Recipe mean | Frozen 20% | Gain |
|---|---:|---:|---:|
| Entire remaining curve | .04741 | .04475 | +.00267 |
| Flat schedule | .04711 | .04465 | +.00246 |
| Cosine schedule | .04772 | .04485 | +.00287 |
| Final loss | .02220 | .02211 | +.00009 |
| Steepest-drop timing MAE, intervals ending at steps 240–800 | 47.1 steps | 44.6 steps | +2.5 steps |

- **Uncertainty is substantial.** The frozen model won on 50 of 96 runs and 6 of 12 rates. Its mean gain had a descriptive 95% paired rate-bootstrap interval of −.00235 to +.00772. The two-sided paired sign-flip p-value was .367 over 4,096 assignments. The fixed rate grid does not guarantee independent, exchangeable signs. The previous [14.1% exploratory gain](../transition-gru-2026-12-26/README.md) shrank on fresh data.
- **The gain concentrates in faster learning.** The rate .001769 supplied 69% of the net gain. Omitting any single rate left a positive mean gain between .00090 and .00419. On the lower six rates the frozen model was worse by .00285 on average. On the upper six it was better by .00818. This low/high breakdown is descriptive and differs from the interleaved screening split.
- **The gain fades with horizon.** From steps 200–360 the reference and frozen MAEs were .08212 and .07387. That window accounted for 96.7% of the total reduction in absolute error. From steps 600–800 the errors were .02398 and .02409. When the curve flattens, a horizontal shift barely changes the predicted loss. The simpler last-loss alignment control scored .05544 across the curve.

## Did picking a challenger work?

The screening stage chose the lowest trajectory MAE among 22 fixed challengers on six prespecified rates. The [selection receipt](selection.json) was [pushed before the confirmation scores were read](https://github.com/g4nesh/td-model/commit/ccc3c601abc7a09dfb8640ff2b470b79461d10fe). Both halves had 48 runs. No method was refitted on either half.

| Method | Screening MAE | Reserved MAE |
|---|---:|---:|
| Recipe mean | .04591 | .04892 |
| Frozen 20% | .04515 | **.04435** |
| Selected loss-only timing model | **.04072** | .04779 |

The chosen challenger learned shifts from development folds with a whole learning rate left out. On the reserved rates it lost to the frozen predictor by .00345. Its paired gain interval against frozen was −.00976 to +.00333. It beat the recipe mean by .00112, with interval −.00942 to +.01232. Neither ordering is stable enough to promote the challenger.

## What worked in the wider comparison?

These are **descriptive** results after comparing all 24 methods on all 96 runs. The last two columns count runs whose predicted perplexity was within 5% at the endpoint or at all 16 queries. Perplexity equals exp(NLL) for these byte targets. Seed accuracy compares pairs within each rate and schedule at each step, awarding half credit for a predicted tie.

| Method | Curve MAE | Final MAE | Seed accuracy | Final hits | Whole-curve hits |
|---|---:|---:|---:|---:|---:|
| Historical recipe mean | .04741 | .02220 | 50.0% | 88 | 11 |
| Frozen 20% | .04475 | .02211 | 57.2% | 87 | 9 |
| Loss-only timing | .04426 | .02163 | 57.6% | 87 | **16** |
| Loss plus three state components | **.04348** | **.02028** | 64.3% | 87 | 6 |
| Timing with Adam statistics | .04593 | .02288 | **75.2%** | 85 | 13 |
| Kernel with state | .04546 | .02247 | 64.4% | 86 | 5 |
| Full-state residual ridge from the earlier study | .09318 | .05044 | 65.1% | 58 | 2 |

**Best candidate for absolute loss.** Projecting gradient and Adam features onto three principal components, then adding those to the loss features in a residual ridge model, reduced pooled curve MAE by 8.3% versus the baseline and 2.8% versus frozen. It placed fifth among all methods on the screening half and first on the reserved half. It also missed the whole-curve tolerance on 90 runs. This is a candidate for fresh replication.

**Best candidate for ranking.** Timing with Adam statistics correctly ordered 1,733 of 2,304 within-recipe seed comparisons across all steps, including 104 of 144 at the endpoint. Those pairs reuse the same trajectories. A squared-error breakdown helps explain why better ranking did not translate directly into better forecast accuracy. Relative to the recipe mean, the Adam model lowered the component from missed seed differences from .00352 to .00162 but increased the component from shared recipe error from .00153 to .00289.

**Do the state measurements contain useful information?** In a separate [diagnostic](diagnostics.json), we held each run's visible loss history fixed and replaced its state history with each of the three other seeds at the same rate and schedule. All seven paired state models had lower average error with the correct state than with mismatched state. Only two beat their corresponding loss-only versions.

| Family | Loss only | Correct state | Mismatched state |
|---|---:|---:|---:|
| Centered timing | .04475 | .06057 | .06899 |
| Original timing | .04426 | .06439 | .06872 |
| Original residual ridge | .05045 | .09318 | .09840 |
| New residual ridge | .04540 | .05824 | .06850 |
| Kernel | .04754 | **.04546** | .05111 |
| Nearest neighbors | .04958 | **.04623** | .05297 |
| Pairwise ranking with suffix calibration | .04680 | .07834 | .09616 |

Swapping states can create unrealistic inputs. Distance weights also change when adding state to the kernel and neighbor methods. This diagnostic measures reliance on a matched state, with no causal interpretation. The full set of features can improve the ordering signal while producing corrections of the wrong size. Forty development runs offer limited information for estimating those corrections.

## Next test

Freeze the three-component model as the sole new primary candidate. Compare it with the frozen 20% model and recipe mean on fresh rates, using the same seeds across schedules. Separate the prediction of the average recipe curve from seed deviations. Give the latter a regularized Adam-based ranking score calibrated on development recipes only. Test forecast **scale** separately from ranking. Keep the terminal and late-window errors visible alongside whole-curve MAE and require replication before expanding to other architectures. Longer budgets and a different validation slice are separate transfer tests.

## Execution and checks

- The [plan and predictor lock](https://github.com/g4nesh/td-model/commit/4791baefbb3abe146eb5a1ef467ab34e99ab7682) preceded every new run. The [single-device launcher](https://github.com/g4nesh/td-model/commit/cc0b277) used the only available A100 on the existing migration of `gscion_traj_runs`. Both profile seeds ran on that same device. No replacement pod was created.
- The [audit](audit.json) verified 96 completed attempts with no failures or exclusions, 48 identical warmup pairs, 96 seals issued before training resumed, 192 bound checkpoints and two profile checkpoints in the transfer inventory. The new methods used only the original 40 development runs. All 48 historical primary fixtures reproduced exactly. All 36,864 new scalar predictions replayed within 8.89 × 10⁻¹⁶. The [scorer](../../scripts/meta_results.py) and verifier are separate. The [metrics](metrics.json) record grouped uncertainty and the complete descriptive tables.
- Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4 and one A100-SXM4-80GB. The pod passed 36 tests, both unchanged-resume and sibling checks, and both profile checks. Four concurrent workers performed 76,800 target updates in 556.7 wall seconds. The 2,197.4 summed worker-seconds include overlap and I/O. Profiles were separate. The container started at 00:04:58 UTC on December 27. Collection ran from 00:08:28 to 00:17:44.7. RunPod confirmed stop at approximately 00:18:07, about 22 seconds later. The 13-minute service window at $2.19/hour is approximately $0.48, excluding storage and subject to billing rounding.
- Every [pod file](pod-files.sha256) matched the Mac before shutdown. The [private snapshot](https://github.com/g4nesh/td-model/releases/tag/meta-gru-2026-12-27) includes all 500 pod files plus 288 state swap records and their summary in two separate diagnostic files. The [handoff](../../docs/local-handoff.md) explains how to restore the chain.
- The Mac passed 436 pytest tests with 23 skipped and 97 unittest tests. Both design validators, source JSON checks and Git whitespace checks passed. A separate calculation reproduced all 2,304 per-run MAE and tolerance records. The standalone predictor matched the 1,536 frozen NLL forecasts within 4.45 × 10⁻¹⁶. All 2,304 JavaScript plot paths were exercised in Node with a simulated document. The metrics, score table, replay, state swaps and diagnostics reproduced byte for byte using the saved selection receipt.
- [GitHub verified all 43 assets](../../catalog/artifact_snapshots/meta-gru-2026-12-27.published.json). A [fresh download](../../catalog/artifact_snapshots/meta-gru-2026-12-27.verified.json) of all 41 archive parts matched all 502 files and 4,422,227,481 uncompressed bytes without creating or replacing a local file.
