# When does the GRU loss drop?

[Interactive replay of the seven original methods](replay.html) · [All 1,008 forecast scores](scores.csv) · [Study design and reproducible commands](../../docs/transition-gru.md) · [Exploratory predictor](centered.json)

**The recipe average won the prospective test for trajectory accuracy.** The learned timing model tied it on the primary timing metric at 15% of training and predicted the rest of the curve less accurately. Adding gradients and Adam statistics helped rank seeds against a weak loss-only comparator, but made absolute forecasts worse at every target learning rate.

**A promising follow-up is to learn how each seed departs from its recipe average.** After examining the results we tried this approach locally. Using only validation losses through 20% training reduced trajectory error 14.1% here and 16.8% on 16 earlier GRUs. Both panels had already been examined. A fresh prospective test is still needed.

## What the GPUs ran

We trained 40 development and 48 evaluation runs of a 1,894,320-parameter, four-layer GRU on pinned WikiText-2 bytes. The development set had five rates and the evaluation set six different rates. Each rate used four initializations, each continued on flat and cosine schedules. All 88 runs completed. The two additional GPU verification profiles stayed outside the study.

We took one forecast per observation budget on each evaluation run. The step-40 forecast was sealed before training past 40, and likewise for steps 120 and 160. The three estimates never feed one another. Predictions cover the same 16 steps, 200 through 800 in increments of 40. The comparison is over the final 75% of training. The early cutoffs have an extra unscored gap.

For the baseline, interpolate the four-seed averages at neighboring log learning rates from the same schedule. This uses the same 40 completed development runs as each learned method and no current-run measurements. For the timing model, predict how far to slide this curve forward or backward using a regularized linear model. For the residual model, directly predict the 16 changes to the average curve.

## Results before any changes to the method

Errors measure validation negative log likelihood in nats per byte. Timing error measures distance in training steps between predicted and actual largest 40-step loss drops, considering intervals entirely within the common window. The last two columns count runs within 5% relative byte perplexity at the endpoint or every scored point.

| Inputs and model | Observed | Trajectory MAE | Timing MAE | Seed order | Endpoint MAE | Final hits | All 16 hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recipe average | None | **.04092** | 42.5 | 50.0% | **.02040** | 42/48 | **11/48** |
| Timing from losses | 5% | .04962 | 45.0 | 27.6% | .02100 | 42/48 | 9/48 |
| Timing from losses | 15% | .04910 | 42.5 | 38.4% | .02143 | 43/48 | 7/48 |
| Timing from losses | 20% | .04669 | 43.3 | 47.6% | .02047 | 43/48 | 5/48 |
| Timing plus gradients and Adam | 5% | .06435 | 39.2 | 67.5% | .02371 | 41/48 | 3/48 |
| Timing plus gradients and Adam | 15% | .06852 | 45.8 | 53.1% | .02538 | 39/48 | 3/48 |
| Timing plus gradients and Adam | 20% | .06843 | 45.0 | 63.2% | .02564 | 40/48 | 3/48 |
| Timing plus gradients only | 15% | .06623 | 42.5 | 48.4% | .02415 | 40/48 | 4/48 |
| Timing plus Adam only | 15% | .06066 | 44.2 | 31.1% | .02299 | 43/48 | 5/48 |
| Direct residual from losses | 15% | .05908 | 48.3 | 44.5% | .03524 | 36/48 | 7/48 |
| Direct residual plus both | 15% | .09885 | 65.8 | 54.3% | .05892 | 16/48 | 2/48 |

The [complete metrics](metrics.json) include all three cutoffs, all seven methods, individual time points, schedule splits, and the four planned contrasts. An exact resampling of the six learning-rate groups gives descriptive intervals. The 48 runs share schedules and seeds, and comparisons within a run are correlated.

### 1. Learning the timing

At 15% the loss-based timing model and recipe baseline both missed the steepest drop by 42.5 steps on average. The paired timing gain was 0 steps, with a descriptive 95% interval of −10.8 to +13.3. Only one of six rates improved on trajectory MAE. Timing here is measured on a coarse grid. Half the targets were already at or below 3 nats at step 200, so this metric cannot determine the exact onset of every transition.

The strongest timing result in the original grid was the Adam-only addition at 20%, with 38.3 steps of error, but .05258 trajectory MAE. That is an exploratory comparison. Even choosing shifts with full knowledge of future outcomes gave .02421 MAE and 22/48 whole-curve hits. This [hindsight diagnostic](recheck.json) shows both the headroom and limitations of sliding a fixed curve.

### 2. How long to observe

From 5% to 15% the loss-based timing model gained .00052 nats on average, with a paired interval of −.00780 to +.01209. From 15% to 20% it gained .00241, interval −.00279 to +.00703. Neither improvement established a reliable cutoff advantage. All three lost to the common recipe baseline.

The [earlier study](../architecture-study-2026-12-26/README.md) found that a seed ahead at 15% stayed ahead in 112 of 128 later comparisons. The identical ordering rule scored only 36.1% at 15% here, compared with 55.7% at 5% and 57.3% at 20%. The earlier result did not replicate.

### 3. What internal state tells us

At 15%, six gradient and six Adam features lifted seed ordering by 14.8 percentage points over loss-only timing, interval +3.5 to +28.1 points. The resulting 53.1% is close to the 50% credit for tied predictions. State increased trajectory MAE by .01942 in aggregate and worsened it at all six rates. It improved relative ordering without reliably predicting the size of the gap. The 67.5% ordering score at 5% is worth retesting separately.

Each rate and schedule gives six unordered pairs of four seeds. We give predicted ties half credit, exclude actual ties and score the same 72 pairs over 16 times. These are repeated measurements, not 1,152 independent trials. [Diagnostics](diagnostics.json) split errors within and between recipes and give the latest-loss ordering control.

## Why the first model struggled

- The original timing labels mix two tasks. Leaving out an entire training rate forces the model to correct interpolation errors as well as seed differences. At the two boundary rates it extrapolates. Mean target shifts across the five development rates were −46.5, +22.5, +4.5, +66 and −86 steps. A timing correction can be driven by the choice of reference curve.
- At 20%, the full model had 60 active inputs for only 40 development runs across five learning rates. Its loss-only counterpart used 12. This makes overfitting plausible. The full model's error in the mean curve of each rate and schedule was .0609 RMSE versus .0357 for loss alone. Within-group RMSE also rose from .0553 to .0707.
- At a 5% tolerance, a good endpoint can hide bad timing. Even the best original average trajectory had 42 successful endpoints and just 11 entire curves inside the band.

## Exploratory change after inspecting the results

Compute a mean across all four development seeds of each recipe. Subtract that mean from the features and shift labels within each group. Train on differences among seeds, with clipped features and stronger regularization. At inference estimate the mean from the development runs only. Each target contributes just its own prefix. The changes were made together, so this comparison cannot isolate which one helped.

| Evaluation panel | Recipe MAE | Centered at 5% | Centered at 15% | Centered at 20% | 20% rates improved |
|---|---:|---:|---:|---:|---:|
| 48 fresh runs used for the original test | .04092 | .03965 | .04022 | **.03515** | 4/6 |
| 16 earlier large GRUs, same fitted weights | .05703 | .05874 | .06025 | **.04745** | 4/4 |

At 20%, the new panel's MAE gain of .00577 had a descriptive interval of −.00062 to +.01360. The highest learning rate supplied 69% of the net gain. Omitting it left a .00213 gain. Seed ordering was 72.4% here and 56.3% on the earlier panel. The 20% loss-only model hit 43/48 endpoints and 12/48 entire curves here. It hit 16/16 endpoints but 0/16 entire curves on the earlier panel.

A [simple alignment rule](alignment.json) matched the last loss to the closest point on the reference. At 20% it gave .04876 and .05170 MAE respectively, worse than the centered model. It timed the steepest drop slightly better on the new panel, 36.7 versus 40 steps, and stayed within 5% on five whole curves in the earlier panel. Which method to use depends on the metric. The [centered fit](centered.json), [576 replayed predictions](centered-predictions.jsonl) and [two-panel results](recheck.json) are preserved separately.

**Next experiment.** Freeze the centered 20% model unchanged and collect fresh, bracketed learning rates and seeds. Compare against the recipe average and last-loss alignment with equal weight per rate. Measure trajectory MAE first, then timing, seed ranking and all-query coverage. Test an explicit seed-ranking objective for state features separately. The current results apply to this small GRU, corpus, validation slice and schedule range. They establish neither cross-architecture transfer nor training-compute savings.

## Reproducibility and cost

- The original implementation and comparison plan were pushed at `cf9a9fe`. [Plan](plan.json) and [model seal](lock.json) are in `a486b22`. Model lock time was 23:16:36 UTC, and the first target began at 23:16:54. The separate exploratory scripts are in `761373e`. A generic line of model metadata mentions training-loss features. The actual feature names, stored inputs and source confirm validation losses and the stated state fields only.
- The [audit](audit.json) checked 88 attempts, 44 pairs with matching warmups, 144 forecast seals, 232 bound training checkpoints and two additional profile checkpoints. The latter were verified by transfer hashes. The verifier refit the saved model within 1.63e−14 and reconstructed all 16,128 predictions within 4.45e−16. The scorer and verifier are separate. The scorer alone makes no provenance claim.
- Two A100-SXM4-80GB GPUs hosted four workers. Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and NumPy 2.5.4. CUDA restoration, state measurement and sibling checks passed on each device. The pod passed 26 tests. On the Mac 394 pytest tests passed, 23 skipped and 91 unittest tests passed. The offline rendering logic was exercised across all 1,008 forecasts. The documented replay reproduced the analysis files byte for byte.
- Development took 185.6 wall seconds for 32,000 training steps. Evaluation took 220.3 wall seconds for 38,400 steps. The 1,611.8 summed worker-seconds overlap and include writes and forecasts. The migrated pod was running at setup. Its service started around 23:06:05. Connection setup, installation and preflight took place before development at 23:13:29. RunPod confirmed stop at 23:20:58, 23 seconds after the last target finished. The approximately 15-minute service window corresponds to about $1.09 at $4.39/hour, an estimate rather than a billing receipt.
- [All 577 pod files](pod-files.sha256) matched the Mac before shutdown. The [private GPU snapshot](https://github.com/g4nesh/td-model/releases/tag/transition-gru-2026-12-26) contains 5,330,743,272 uncompressed bytes. The [separate exploratory snapshot](https://github.com/g4nesh/td-model/releases/tag/transition-centered-2026-12-26) contains five new analysis artifacts. Fresh downloads matched all local files in both the [GPU verification](../../catalog/artifact_snapshots/transition-gru-2026-12-26.verified.json) and the [exploratory verification](../../catalog/artifact_snapshots/transition-centered-2026-12-26.verified.json). Use the [handoff](../../docs/local-handoff.md) for restoration.
