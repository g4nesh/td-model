# How far can 5% of training see?

**December 26, 2026 · exploratory WikiText-2 experiment · two A100-SXM4-80GB GPUs**

The most useful clue is short-lived. Starting with a matched historical curve and correcting it using early losses and training state reduced error at the **10% measurement by 30.9%**. After that, its average error was 0.7% higher than the historical mean. For the original goal of simulating an entire future run from 5%, the pilot does not clear the bar.

[Explore the 11 saved methods](replay.html) · [Read the protocol and reproduction steps](../../docs/trajectory-gpu-pilot.md) · [Inspect errors by query](errors-by-query.csv) · [Inspect signed bias](bias.csv)

Download the HTML and open locally to switch between matched seeds, compare forecasts and reveal later measurements. All results were computed retrospectively from the same panel. The last three methods were added after seeing the original results. The viewer embeds the outcomes for replay.

## What improved

The original learned models struggled with the shape of the curve. In a **post-hoc follow-up** we centered each run on the average of comparable historical runs, then learned one small linear correction per horizon. The target's observations stop at 5%. A training row's reference excludes its own recipe. No held recipe supplies a reference or a training label. All 12 fits used the same fixed ridge penalty per row. The GPU fits reused the same observations and splits, so this is a hypothesis for replication.

| Historical forecast | 10% MAE | 19-point MAE | Final MAE | All 19 within 5% |
|---|---:|---:|---:|---:|
| Mean of six matched runs | .05266 | .01809 | **.01087** | 92/192 |
| Add early-loss correction | .04418 | .01763 | .01108 | 94/192 |
| Add early losses and token loss distribution | .04432 | .01814 | .01135 | 100/192 |
| Add early losses and all state summaries | **.03638** | **.01733** | .01148 | **109/192** |

The 4.2% mean improvement for the full correction is fragile. It won 13 of 24 recipe groups, with an average error reduction of .000754 nats/byte and a descriptive 95% recipe bootstrap interval of [−.000361, .001841]. Its advantage over correcting with scalar losses alone was .000298 [−.000473, .001133]. At 10%, it won 19/24 groups against the historical mean and 17/24 against the early-loss correction. Excluding that first query changes the comparison to .01627 versus .01616 over the remaining 18. **End-of-run MAE increased 5.6%.** Both the mean and combined correction hit the 5% endpoint tolerance 191 times, yet neither hit 1% at every point on any run. [Correction metrics](residual-metrics.json) · [Independent checks](residual-verification.json)

## Did a learned notion of progress help?

Yes, within familiar budgets and schedules. It beat the elapsed-time and cumulative-LR neural controls in all 24 recipe groups. It reduced average trajectory error by 33.0% and 20.4%, respectively. The absolute improvements were .03825 [.03114, .04592] and .01996 [.01627, .02388]. The historical mean beat learned progress in every group. The baseline has unusually good support here because every target has six closely matched historical runs.

The following are the **original** results. MAE measures absolute error in validation nats per byte, averaged over the indicated queries and runs. The last three columns count runs out of 192 where the absolute relative byte-perplexity error met the specified tolerance. We compute that error as `abs(exp(predicted_loss - measured_loss) - 1)`.

| Forecast at 5% | Trajectory MAE | Final MAE | Final within 1% | Final within 5% | All 19 within 5% |
|---|---:|---:|---:|---:|---:|
| Historical mean | 0.01809 | 0.01087 | 109 | 191 | 92 |
| Elapsed time | 0.11600 | 0.14131 | 0 | 11 | 0 |
| Cumulative learning rate | 0.09772 | 0.10410 | 1 | 43 | 0 |
| Learned progress | 0.07776 | 0.09538 | 5 | 48 | 3 |
| Progress + loss distribution | 0.07678 | 0.09317 | 4 | 54 | 2 |
| Progress + gradients and Adam | 0.08511 | 0.10051 | 9 | 60 | 3 |
| Progress + all state summaries | 0.08489 | 0.09948 | 6 | 65 | 4 |
| All summaries swapped across seeds | 0.08440 | 0.10087 | 8 | 60 | 2 |

The [signed residuals](bias.csv) reveal a systematic shape error. Learned progress underestimated loss at 10% by .280 nats/byte on average, overestimated it at 50% by .063 and underestimated it at 100% by .095. It was too optimistic at the endpoint for 191/192 runs. All clocks equal one at 100%, so endpoint changes reflect the joint fit across horizons. The observed pattern is consistent with an overly smooth shared decoder and limited variation in the training data. This experiment does not isolate which constraint dominates.

Token loss statistics improved the learned clock by a small 1.25% in mean trajectory error, winning 21 of 24 groups. Adding all summaries increased trajectory error by 9.2%. Exchanging state summaries across the held seeds at inference barely changed that model's average error (.08489 to .08440). The combined model also exaggerated seed differences. Its seed-gap trajectory error was .04743 against .02128 for predicting no difference. Swapping state can create inconsistent inputs, so the ablation and the paired diagnostic below carry more weight than the swap alone.

## Does the advantage transfer?

Each transfer panel holds out the target recipe **and** trains only on the source level. Each has 96 targets. The lookup uses the source level with the same learning rate and remaining matched setting. Inputs constant in training are masked to avoid activating untrained neural weights. The planned schedule still determines the analytic clock. These are limited stress tests. Neither exposes the predictor to a range of durations or schedule shapes from which to learn an extrapolation rule.

| Method | 200 → 400 curve | 200 → 400 final | Flat → cosine curve | Flat → cosine final |
|---|---:|---:|---:|---:|
| Historical mean | 0.26830 | 0.15071 | 0.05842 | 0.11022 |
| Elapsed time | 0.23363 | 0.01887 | 0.13090 | 0.24908 |
| Cumulative learning rate | 0.25067 | 0.06577 | 0.20640 | 0.24908 |
| Learned progress | 0.28317 | 0.10124 | 0.20605 | 0.23348 |

The learned advantage did not transfer. On 200 → 400, elapsed time hit the 5% endpoint tolerance on 92/96 runs, but **0/96** met it at every point. Its MAE at 25% was .407. Learned progress hit 39/96 endpoints and 0/96 full curves. On flat → cosine, none of the neural forecasts met the 5% endpoint tolerance. Lookups met it on 19/96 endpoints and 12/96 full trajectories. A single accurate endpoint can conceal substantial errors throughout training.

## Can the model tell two seeds apart?

The single-run model can be right about a recipe and still predict the same curve for both seeds. A second diagnostic gave the predictor **both** runs' early observations and asked it to predict the higher-numbered seed's loss minus the lower-numbered seed's loss. This is a different input budget from forecasting one run. The 96 pairs belong to 24 recipe groups. Flat and cosine continuations share each seed pair's early history.

| Ridge inputs | Gap MAE at 10% | Gap MAE across 19 points | Gap MAE at 100% |
|---|---:|---:|---:|
| Always predict no gap | .05756 | .02128 | .01231 |
| Early losses alone | .04507 | **.02102** | **.01225** |
| Early losses + token loss distribution | .03789 | .02117 | .01272 |
| Early losses + gradient and Adam summaries | .04265 | .02151 | .01241 |
| Early losses + both state blocks | **.03664** | .02129 | .01279 |

The strongest lead appeared at the **first future measurement**. At 10%, the combined model reduced paired error by 18.7% versus early losses, winning 16 of 24 recipe comparisons. The loss distribution by itself provided most of this improvement. The mean reduction was .00843 nats/byte, with a descriptive recipe bootstrap interval of [.00326, .01414]. This is a post-hoc finding across [19 horizons](gap-by-horizon.csv), with no multiple-comparison adjustment. The smaller 15% and 20% improvements had intervals spanning zero. The combined model did worse at every measurement from 25% to 100%.

Across the full grid, the change in error from adding both state blocks was unfavorable by .00027, with an improvement interval of [−.00112, .00067]. Early losses alone picked the lower-loss seed at the end in 57/96 pairs. The combined model got 45/96. No method convincingly beat predicting a zero seed gap across the full horizon. The median absolute endpoint gap was just .00893 nats/byte. This test covers a linear relationship shared across conditions, one gradient measurement and one fixed set of validation positions. More expressive or time-averaged measurements remain open.

## What the training runs establish

* All 192 runs completed. The two schedules had identical validation histories and 60 identical state summaries through 5% in **96/96** matched cases. They then followed separate learning-rate policies. The constant post-warmup rate finished lower in 95/96 cases. Mean absolute endpoint separation between schedules was .11035 nats/byte, around nine times the .01231 separation between seeds. The comparison changes both decay shape and total learning-rate exposure. It says little about a longer training budget.
* The 24 groups cross six peak learning rates with four weight decays. All eight duration, seed and schedule variants stay together in one of four held folds. Each held group has training examples at the same learning rate with three other decays. The historical baseline averages six curves at that rate, duration and schedule. This is a favorable interpolation setting for that baseline. The panel contains one small architecture and one dataset.
* The predictor sees the recipe, planned schedule and four scalar validation losses at 0%, 1%, 2.5% and 5%. State arms can use 11 summaries of the validation token losses and/or 49 summaries of clipped gradients, the pre-clip norm and Adam moments. The last-update gradient and moments are read at the cutoff. Per-run predictions use no later observations. The suffix is evaluated every five percentage points from 10% to 100%. Metrics use the same fixed 2,048 validation byte targets throughout. Perplexity here is per byte. The text test split was never used.
* The 200- and 400-step runs train on 102,400 and 204,800 byte targets, respectively. They are short. These are retrospective cross-fitted predictions. They cannot establish the feasibility of replacing full-scale pretraining, a calibrated forecast distribution, KL prediction or compute savings.

## Most useful next experiment

Freeze the historical mean, prefix-only correction and full correction. Add one explicitly time-limited version that applies the full correction at 10% and uses the matched mean thereafter. Compare those four on fresh runs with unseen intermediate rates and at least three training durations, keeping one longer duration out of fitting. Predefine the rule for interpolating history at missing rates and durations and apply the same rule to all controls. Increase independent training recipes and repeat seeds within each. Include both flat and decay schedules in training before withholding a different decay shape. Save predictions before continuing past 5%. Prioritize full-grid MAE and separately report endpoint and all-points tolerances. Treat the 10% result as a secondary replication target. The time limit is motivated by this exposed panel, so scoring it here would overstate its evidence.

## Execution and verification

* Ran on the existing `gscion_traj_runs` pod, Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, driver 595.112.13. [Collection source](https://github.com/g4nesh/td-model/commit/f23a62a) · [Forecast source](https://github.com/g4nesh/td-model/commit/3ac7109) · [Replay source](https://github.com/g4nesh/td-model/commit/c1f7573) · [Correction source](https://github.com/g4nesh/td-model/commit/1b8007f)
* Both GPUs passed deterministic resume and sibling isolation. Two excluded verification runs completed 2,360 optimizer updates including replay. Both matched the saved suffix, final state and uninstrumented training state exactly. Main collection ran 19:21:30–19:33:49 UTC, 739 seconds in parallel, 1,413.3 summed worker seconds, 57,600 optimizer steps and 29,491,200 training byte targets. Reading cutoff state took 6.57 summed seconds. This excludes other evaluation overhead. All 384 panel checkpoints plus four profile checkpoints were verified.
* Fitting and audit ran 19:33:53–19:38:07 UTC. The 72 primary neural fits took 243.9 seconds. In parallel, 16 paired diagnostic fits took 1.66 seconds followed by two sets of 36 transfer fits taking 123.2 and 122.8 seconds. Each neural forecast averages three initialization seeds. The follow-up's 12 CUDA ridge fits and scoring took 1.07 seconds inside the runner. These are wall times, separate from billed uptime.
* Replayed all **144** neural models on CUDA with held suffixes removed, reconstructed train-only scaling and reproduced all 5,760 individual forecasts including swaps with zero maximum difference. Rebuilt the paired ridge predictions on CPU within 4.2e-17. An independent NumPy check verified 2,304 correction donor sets, all 768 follow-up prediction rows and all 12 fitted coefficient matrices. No failed or censored panel runs. Training and validation bytes match the pinned WikiText-2 raw v1 snapshot at Salesforce/wikitext revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
* Intervals use 4,000 recipe-level resamples conditional on fitted models. Overlapping fits and the fixed design limit inference. A recipe here means one LR × weight-decay combination. Counts of seeds, schedules and future points do not increase the number of independent recipes.
* [Panel plan](plan.json) · [Collection audit](collection-audit.json) · [Primary metrics](metrics.json) · [Forecast and transfer audit](forecast-audit.json) · [Paired metrics](gap-metrics.json) · [CUDA replay](replay-verification.json). The primary metrics file alone does not check fold membership. The separate forecast audit checks fold receipts, ensemble arithmetic, reference selection and model hashes.
* Both private releases were downloaded into fresh caches and checked against the Mac. [GPU pilot and checkpoints](https://github.com/g4nesh/td-model/releases/tag/trajectory-gpu-2026-12-26) contains 1,176 files. [Follow-up](https://github.com/g4nesh/td-model/releases/tag/trajectory-residual-2026-12-26) adds 16. The [snapshot catalog](../../catalog/artifact_snapshots/latest.json) lists them after the base and earlier supplement. For the combined viewer pass `--residual runs/trajectory-residual-2026-12-26` to the replay renderer with a fresh output path.
* Both source-map JSON checks and the study and forecasting structural validators passed. Local pytest reported 276 passes, 15 skips, 46 subtests and one joblib CPU-count warning. Local unittest discovery passed 63 tests. The PyTorch training extra is absent locally. The pod passed 103 targeted training, forecasting, restoration and scoring checks, then eight checks for the follow-up including repeated shared tests. The offline replay was exercised in headless Chrome on desktop and at 380 pixels wide.
