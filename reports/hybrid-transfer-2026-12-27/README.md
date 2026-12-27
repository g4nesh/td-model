# Forecasting the last 80% across architectures

[1,600-step replay](replay.html) · [3,200-step replay](double-replay.html) · [Run a forecast](../../docs/hybrid-transfer.md#run-the-saved-predictor-on-one-prefix) · [All first-panel scores](scores.csv) · [Private artifact release](https://github.com/g4nesh/td-model/releases/tag/hybrid-transfer-2026-12-27)

**The most promising result was matching the training curve to a reference at a similar stage of learning.** On 16 unseen-architecture runs at 3,200 updates, joint alignment reduced average error 33% versus the simple decaying offset and won at all four learning rates. It was within 5% of actual perplexity at every query on just 5 of 16 runs. It also lost to the simple rule in a separate 1,600-step replay. Treat it as a candidate for replication.

The fixed hybrid beat the older frozen 20% and PCA methods on pooled trajectory error in both panels. It lost to a plain GRU recipe mean in both, missing the prespecified objective. Directly adding state information helped within GRU at 1,600 steps. That benefit failed to carry over to both unseen architectures.

![Trajectory and endpoint loss error by model family and horizon](transfer.svg)

## The 3,200-step test

We locked the [second design](double-plan.json) before the 1,600-step targets finished. All 29 methods used the same frozen GRU development bundle. None learned from the first panel's outcomes. The new runs had four different rates, a single fresh seed per rate shared across models and schedules, and the same 5% warmup fraction. The five observations ended at step 640. The 16 predictions spanned steps 800 to 3,200. The panels differ in rates, seeds and duration, so their difference cannot isolate an effect of training longer.

All columns below refer to the 16 unseen runs, half LSTM and half TCN. Errors are mean absolute validation NLL differences in nats per byte. Late covers the ten observations beyond 1,600. Hits require relative byte perplexity error at most 5%.

| Sealed method | Full curve | Late | Final | Final hits | All 16 |
|---|---:|---:|---:|---:|---:|
| Frozen 20% | .54615 | .44674 | .41087 | 0 | 0 |
| PCA | 1.02633 | .59387 | .14385 | 2 | 0 |
| Long GRU recipe mean | .19082 | .16526 | .15163 | 3 | 2 |
| Fixed hybrid | .25115 | .29243 | .31549 | 4 | 0 |
| State hybrid | .17169 | .14953 | .13686 | 4 | 1 |
| Decaying offset | .06336 | .07570 | .08464 | 5 | 2 |
| Accumulated learning rate | .05955 | .06745 | .07573 | 6 | 3 |
| Elapsed steps with log-time tail | .04765 | .05536 | .06713 | 8 | **6** |
| Joint alignment | **.04223** | **.04871** | **.05735** | **9** | 5 |

The fixed hybrid lost to the recipe mean at every rate. The other planned comparison, accumulated learning rate versus the decaying offset, gave a small mean gain of .00381 with a descriptive interval of [−.00248, +.01464]. It won one of four rates. This clock worked especially well on GRU and TCN, but over the unseen panel it had .0335 error with flat schedules and .0856 with cosine.

### What made joint alignment work?

The [joint offset rule](../../scripts/hybrid_progress.py) searches the historical GRU trajectories for a rate and time shift that match the **last three** early losses. It penalizes large departures from the planned rate and time, anchors the projected curve at the latest observed loss, and keeps the offset as training continues. It uses no internal state. The best result needs both components. Fitting rate alone scored .15082, and fading the offset after matching time and rate scored .08747. Keeping the offset reduced this to .04223. The algorithm does not modify training.

Joint alignment scored .03000 on LSTM and .05446 on TCN. Against the decaying offset its gains in ascending rate order were .02118, .01789, .03713 and .00831. The [four-rate paired interval](shift-sensitivity.json) is [.01153, .03232]. We noticed the winner after ranking 29 methods. This interval omits selection uncertainty and there is only one seed per rate. Its 173/256 accurate individual measurements translated to 9/16 accurate endpoints and 5/16 accurate whole curves. The log-time tail achieved one more whole-curve hit.

Try the first LSTM prefix locally with the saved fit.

```sh
.venv/bin/python -m scripts.forecast_hybrid reports/hybrid-transfer-2026-12-27/example-progress.json --method joint_offset
```

### Testing the time-shift limit after seeing the results

All eight longer TCNs reached the 10% upper limit. The [sensitivity analysis](shift-sensitivity.json) replays eight limits on both panels, changing only the shift range. Relaxing the cap to 15% cut TCN error from .05446 to .02668 on the longer panel, and from .04151 to .02141 on the shorter one. It raised the longer GRU error from .04636 to .07201.

An [experimental rule](adaptive.json) allows 15% movement if loss at 20% already beats the best same-schedule GRU mean at halfway. Otherwise it allows 7.5%. Replaying it on the longer panel gave .02834 unseen error and 7/16 whole-curve hits. On the shorter panel it barely changed pooled unseen error (.13702 to .13505) and worsened TCN error (.04151 to .05879). Both limits and the decision rule were chosen with these outcomes available. Run with `--method adaptive` to reproduce the exploratory prediction. Its output carries this caveat.

## What carried over at 1,600 updates?

Every method saw five validation observations up to step 320. The hybrid could also use 48 gradient and Adam statistics. It made 16 predictions for steps 400 through 1,600 in one call before training resumed. Every run reached the planned endpoint.

The first four numeric columns are mean absolute errors over the entire forecast, in nats per byte. **Unseen** averages the 24 LSTM and 24 causal convolution (TCN) runs equally. Late error covers the last ten observations, all strictly after step 800. The last two columns count unseen runs with byte perplexity within 5% at the endpoint or at **every** forecast step.

| Sealed method | GRU | LSTM | TCN | Unseen | Late | Final | Final hits | All 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen 20% | .38431 | **.15424** | .60988 | .38206 | .30500 | .26578 | 6 | 0 |
| PCA | .39407 | .16641 | 1.52390 | .84515 | .49070 | **.09943** | 10 | 0 |
| Long GRU recipe mean | .02534 | .39422 | .20630 | .30026 | .24508 | .21901 | 0 | 0 |
| Fixed hybrid | .07061 | .26154 | .40333 | .33243 | .37368 | .38492 | 3 | 0 |
| GRU-selected state hybrid | **.01655** | .31519 | .17886 | .24703 | .19968 | .17788 | 2 | 0 |
| Loss-only correction | .02165 | .30659 | .16252 | .23455 | .19079 | .16982 | 3 | 0 |
| Decaying offset | .02202 | .18710 | **.03512** | **.11111** | **.10207** | .11017 | **18** | **6** |

The frozen and PCA models were built for 800 updates. We kept their weights and preprocessing and substituted corresponding fractions of the new budget. They have no native long-horizon input. Their original 96 forecasts replayed to within 4.5 × 10⁻¹⁶. The 1,600-step models had the additional benefit of 16 completed GRU runs. The primary test therefore used the **long recipe mean** as the matched comparison.

**The primary test missed.** The fixed hybrid beat that mean at two of six rates. Its mean gain was −.03217, with a descriptive 95% paired interval of [−.10229, +.03974]. It beat frozen 20% by .04963 (4/6 rates) and PCA by .51272 (6/6 rates). But at the final step the hybrid was worse than all three. The apparent win over PCA mainly reflects very poor PCA predictions in the middle of convolutional training.

**Choosing on GRU helped, with limits.** We [recorded the choice](https://github.com/g4nesh/td-model/commit/fbccec13212e08584e9636e8918a285de0061056) before scoring LSTM or TCN. The state hybrid beat the long mean on every rate in the unseen panel, averaging a .05323 gain [.04911, .05736]. The loss-only correction beat it there. Neither approached the decaying offset.

On the 24 GRUs, the state hybrid kept the whole curve within 5% perplexity on 20 runs and the endpoint on 23. It identified the better final seed in 10 of 12 pairs. The same test gave 11 of 24 pairs on the unseen architectures. GRU was used for selection, so the 20/24 figure needs independent replication. The [state diagnostics](diagnostics.json) distinguish actual prediction changes from changes that the model proposed and suppressed.

### Why the fixed blend struggled

1. **The future decline changed with architecture.** At step 320 the mean TCN loss was 1.987. It only fell to 1.698. The fixed blend projected a fall to 1.170, inheriting too much of the decline seen on slower GRUs. LSTMs went from 3.117 to 2.136, while the fixed blend predicted 2.296. Treating both early gaps the same way misses in opposite directions.
2. **The state correction mostly switched off.** The mean weight allowed through the gate was .909 for GRUs, .053 for LSTMs and below 10⁻³⁵ for TCNs. The TCN output equaled the state-free ablation in all 24 cases. Across both unseen models dropping the state terms changed curve error from .33243 to .33155. The fixed blend's main problem was the inherited curve shape.
3. **PCA extrapolated far beyond its training range.** Its ridge model combines scalar loss and recipe inputs with three principal components of training state. On TCN, the scalar block reached 140.25 training standard deviations and the component scores reached 19.96. At step 640, mean signed error was +3.79 nats per byte. Limiting the scalar block alone to ±3 reduced TCN curve MAE from 1.524 to .399, while limiting only the state scores raised it to 1.708. The rate and schedule columns were already inside ±3. This [post hoc sensitivity check](pca-audit.json) isolates an extrapolation problem in the scalar loss inputs.

### How much does progress matching buy?

The decaying offset starts with the GRU reference curve for the known learning rate and schedule. At a future update *t* it adds the gap observed at step 320 multiplied by 320/*t*. This simple rule had the lowest unseen trajectory error of the 19 sealed methods. It was much better on TCN than LSTM.

Six additional [offline replays](progress.json) used the same prefixes. Their code was [frozen before target collection](https://github.com/g4nesh/td-model/commit/77cdc0f), and we saved their [prediction digest](progress-predictions.sha256) before selecting the GRU challenger. Matching a virtual learning rate to the observed losses and then shrinking the remaining offset gave .10843 versus .11111. The .00268 gain won only three of six rates [−.00621, +.01183]. Whole-trajectory hits rose from 6 to 13, all TCNs. A separate time-shift version hit 23/24 GRUs. These are exploratory comparisons across multiple methods.

The scalar-input PCA issue persisted in the longer cohort. On 3,200-step TCNs, clipping that block alone reduced error from 1.647 to .497. Clipping only state components increased it to 1.840.

## Is a completed run from the new architecture worth collecting?

These are retrospective experiments with extra information. Each comparison uses identical evaluation rows within that experiment.

| Extra 1,600-step references per model and schedule | Evaluation | Finding |
|---|---|---|
| [One](one.json) at rate .001093 | 40 unseen runs at the five other rates | Adding the donor's recipe-mean residual scored .09923 versus .12428 for the uncalibrated decaying offset. Whole-curve hits rose from 4 to 12. |
| [Four](calibration.json) at the two rate extremes | 32 unseen runs at the four interior rates | Interpolating recipe-mean residuals gave .07621 versus .08256 for decay. Correcting decay itself raised average error to .09146 even as whole-curve hits rose from 4 to 16. |
| [One](one.json) transferred to 3,200 | All 16 unseen longer runs | Correcting the accumulated-LR forecast gave .05614 versus .05955 without a donor. Joint alignment used no target-architecture donors and scored .04223. |
| [Four](double.json) transferred to 3,200 | All 16 unseen longer runs | A fractional anchored reference achieved 8 whole-curve hits but .15749 MAE. The best four-reference rule by MAE scored .08967. |

The first two subsets are different. They do not estimate the gain from buying three additional runs. The reference budgets across all three models and two schedules are 9,600 and 38,400 completed updates. These experiments reused existing measurements. No net compute savings are established.

## What to replicate next

Freeze joint alignment, the adaptive rule, the simple decaying offset and the log-time tail before collecting fresh data. Hold out a new architecture with a different learning speed, add new rates and multiple independent seeds, and repeat the same rates across both horizons. Use whole-curve and final 5% perplexity hits alongside MAE. Report a failure when a training run diverges. Keep all architectures out of the fitting data for a clean transfer test. Only after that comparison should a separate budgeted trial add target-architecture donors.

## Measurement and preservation

- One NVIDIA A100-SXM4-80GB on the migrated training pod, four concurrent workers. Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and NumPy 2.5.4. All three same-device restoration, sibling isolation and state-read checks passed with zero tolerance. The preflights took 38.60 s. GPU environment checks passed 45 tests for the main stage and 42 for the extension.
- 16 GRU development runs and 96 fresh targets completed, with zero failed or excluded collection attempts. Each model had about 1.89M parameters, used AdamW, 512 training bytes per step, a 64-token context and the same 2,048-byte WikiText-2 validation slice. There were 217,600 training steps excluding preflights. This tests two new architectures at matched size on a single dataset. KL, larger-scale transfer and other datasets were outside this evaluation.
- Development, 1,600-step testing and 3,200-step testing spanned 175.59, 779.61 and 514.80 seconds respectively. These wall spans include checkpoint work and exclude setup, inter-stage transfers and preflights. They sum to 24.50 minutes of elapsed collection time on one GPU. The pod reported stopped after both transfers. Actual provider billing can also include setup and storage.
- [Source plan](plan.json) at [151c15d](https://github.com/g4nesh/td-model/commit/151c15d) · [donor lock](lock.json) · [longer runner](https://github.com/g4nesh/td-model/commit/d7fa1a5) · [main audit](audit.json) · [longer audit and scores](double.json) · [selection receipt](selection.json) · [all primary metrics](metrics.json). Each stage uses rate-level paired resampling. Repeated seeds and schedules do not increase the number of rate groups or architectures.
- [First](pod-files.sha256) and [second](double-files.sha256) file inventories cover 591 original GPU files, including 227 full checkpoints. The independent scoring check reproduced the trajectory, late and terminal errors and perplexity counts for all 2,064 sealed forecast vectors. The largest prediction replay difference was below 2 × 10⁻¹⁵. The additional shift and adaptive replay vectors are embedded in their JSON reports on main.
- [Reproduction guide](../../docs/hybrid-transfer.md) · [Snapshot catalog](../../catalog/artifact_snapshots/hybrid-transfer-2026-12-27.json). The private release contains 603 files (5,179,401,532 raw bytes). A fresh download of all 48 parts [matched every local member](../../catalog/artifact_snapshots/hybrid-transfer-2026-12-27.verified.json). For local HTML replay, open the downloaded or checked-out HTML files in a browser.
