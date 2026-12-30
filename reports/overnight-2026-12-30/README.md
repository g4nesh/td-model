# Can a smaller search pay for itself?

**30 December 2026 · Transformer experiments on two A100 SXM 80 GBs**

**Yes for one specific job.** When tuning many similar 10.82M byte Transformers on heavily reused data, a two-recipe shortlist cut total device time by **54.03%**, including its setup. It delivered identical weights to the six-recipe search on 68 of 72 decisions and lower final test loss on the other four. A fixed pair delivered the same 72 winners even more cheaply. The evidence supports a much smaller search in this setting. It leaves open how often a predictor needs to learn that pair.

**What to use.** For that specific workload, start with the fixed pair and two checks of patience. Where the winning recipes are unknown, the two-book calibration paid for itself relative to six trials within the measured campaign. The original adaptive trigger expanded too often. On 25.96M models neither the transferred probe nor a single calibrated recipe with weight averaging preserved quality against the strongest control.

[Two-page paper](../../paper/overnight.pdf) · [LaTeX](../../paper/overnight.tex) · [Overleaf ZIP](../../paper/overnight.zip) · [Private archive](https://github.com/g4nesh/td-model/releases/tag/overnight-search-2026-12-30)

## The test that included setup

We focused on the hardest data-reuse condition from the original study. Each 10.82M SwiGLU model saw 60,000 training bytes. A full 1,600-step run would process 3,276,800 targets, roughly 54.6 per training byte. We used 26 additional authors with two calibration books and 24 evaluation books. We froze the algorithm before training. An exact 128-byte overlap audit of the new splits against one another and 285 earlier splits found no matches. This does not rule out shorter repetitions or establish transfer outside this source.

Each of three campaigns started from scratch. We evaluated six recipes with early stopping on both calibration books and ranked recipes by mean best validation loss. We took the best Adam recipe and the best AdamW recipe. Each could run one validation interval past the later of its two calibration optima. On each new work we trained both to those limits and kept the checkpoint with lowest observed validation loss. Every policy ran independently and paid for scoring its chosen weights on the held-out test segment. The two learned methods each pay for the entire setup in this comparison. The older probe gets its historical bank for free.

| Method | Seconds per job | Training targets, millions | Test loss | Time saved | Upper bound on loss change |
|---|---:|---:|---:|---:|---:|
| Six with early stopping, broad rates | 24.240 | 5.896 | 1.858460 | — | — |
| **Calibrated pair, primary** | **11.144** | **2.694** | **1.858025** | **54.03%** | **−0.000014** |
| Fixed lowest and highest rates | 9.695 | 2.357 | 1.858025 | 60.00% | −0.000014 |
| Calibrated single | 6.530 | 1.547 | 1.856660 | 73.06% | +0.000534 |
| Original three probes | 8.095 | 1.809 | 1.866079 | 66.60% | +0.012149 |
| Promote two of six at 10% | 13.369 | 2.910 | 1.893010 | 44.85% | +0.038769 |

**Cost.** A 24-job campaign took 267.45 summed device-seconds on average, including 50.24 seconds of calibration, versus 581.76 seconds. That allocates about $0.163 vs $0.355 of active device time. Training targets fell from 141.50M to 64.66M, a 54.30% saving. Counting validation and test targets too gave 53.80%. The one-sided 95% lower limits for time and training savings were 53.15% and 53.29% by inversion of the paired t test. Time savings by seed were 54.34%, 54.95% and 52.80%. On point estimates, 17 jobs would cover setup and halve both costs. We measured 24.

**Quality.** Across books there were four wins, 20 exact ties and no losses. Twenty of 24 books individually achieved both half-cost targets and no increase in loss when averaged over seeds. The mean change was −0.000435 nats per byte. The prespecified one-sided t upper bound narrowly cleared zero. The +0.005 test still passed after dropping any one book, but the zero threshold did not always hold. An exploratory one-sided exact sign test on the four non-tied books gives 1/16 = 0.0625 under equal win and loss probabilities. The evidence for preservation is stronger than the evidence for improvement.

**What actually saved time.** Every calibration chose Adam at 0.0002 with decay 0.0001 and AdamW at 0.0031 with decay 0.2. Their limits were 480 or 560 steps for Adam and 560 for AdamW. Simply running these two extremes with patience matched the calibrated pair's weight hashes in all 72 cases and used 13.00% less time including calibration. The calibrated pair used less time per new job after calibration, 9.05 vs 9.69 seconds. At those means it would take 78 jobs to repay calibration relative to the fixed pair. The single-rate diagnostic had the best mean, though four books lost and its upper bound permits some degradation. In all four decisions with different weights the six-recipe winner had lower validation loss but higher test loss. This is consistent with noise in validation rankings. A new user already confident in these two rates has little reason to calibrate over 24 jobs.

[Protocol](../../docs/cold-search.md) · [Sources](../../catalog/cold-text-20261230/sources.json) · [Freeze](cold-freeze.json) · [432 decisions](cold-searches.csv) · [Paired statistics](cold.json) · [Independent checks](direct-check.json)

## What passed the original test

In a recurring optimizer search the three-probe rule used **14.33 seconds per decision** including a new fit and a final test. Running six trials with early stopping took **33.21 seconds**. The probe saved 56.87% of time, 61.87% of training targets and 61.53% of all targets including validation and test. Counting time in the training loop alone gave 58.78% savings. The upper confidence bound on the mean loss change was below zero. Five books still had higher test loss. Averaging within work, 17 of 24 met both half-cost thresholds and had no increase in test loss.

A simpler rule gave a better result. Starting from the best historical recipe for that model family and data reuse level, then finding its stopping point, took **11.58 seconds** with mean test loss **1.68194**. That is 19.19% less time and 0.00632 better loss than buying three probes. It won on 17 books, tied four and lost three. This particular comparison was exploratory. The result supports reusing recipes and estimating a stopping point. The added value of probing several candidates is much less clear.

[Interactive comparison and setup calculator](explorer.html) · [All primary comparisons](claims.csv) · [35 policy and menu combinations](methods.csv) · [1,680 decisions with three test scores each](searches.csv) · [Predictor](predictor.json)

### Outcomes under the frozen rules

Lower test loss is better. Each row shows the most competitive required reference by mean test loss. The pass decision includes every required comparison. Changes are challenger minus reference in nats per byte. Percentages measure reductions. Every policy pays for one deployment.

| Search | Selected policy | Reference | Mean loss vs reference | Change | Upper bound | Time saved | Training targets saved |
|---|---|---|---:|---:|---:|---:|---:|
| 1,600 steps, learning rate | Historical pair | GP-EI | 1.94133 vs 1.94193 | −0.00060 | +0.00023 | 56.72% | 57.14% |
| 1,600 steps, optimizer and rate | Historical single | GP-EI | 1.94669 vs 1.96645 | −0.01975 | +0.00303 | 71.07% | 71.43% |
| Learned duration, learning rate | Single with patience | Six with patience | 1.68144 vs 1.69766 | −0.01621 | −0.01043 | 60.75% | 63.10% |
| Learned duration, optimizer and rate | Three probes with patience | Six with patience | 1.68826 vs 1.69724 | −0.00898 | −0.00137 | 56.87% | 61.87% |

All four passed the 0.005 noninferiority margin, which permits approximately 0.5% higher byte perplexity. **Only the two learned-duration tests also bounded the mean loss change below zero against all required references.** These are mean comparisons. They do not establish identical quality per run. The fixed-duration historical single still ran one full search trial even though it had only one possible choice.

For each claim, the upper bound on loss increase must be below 0.005 and the bounds on time and targets minus half the corresponding reference must both be nonpositive. The four claims use one-sided 98.75% paired t bounds with 23 degrees of freedom, applying Bonferroni across the four claims. Every reference and endpoint must pass within a claim. The fixed comparisons require both six-rate reuse and six trials of Gaussian-process expected improvement (GP-EI). Learned-duration comparisons additionally require six early-stopped candidates. The fixed grid is diagnostic. [Full estimates and whole-book bootstrap](combined.json) · [Independent calculation](independent.json)

### Why the original adaptive rule was expensive

The original rule starts with two candidates and expands to six if the better endpoint has rebounded by more than 0.05 from the second-half minimum. It expanded in **72 of 96 searches**, including all 48 on the larger model. In optimizer search it improved on the original two-candidate shortlist in 31 of 48 contexts, but cost 55.90 seconds vs 63.83 for six fits. Its loss was 2.17995 vs 2.17174. In rate search it took 60.49 vs 63.82 seconds with loss 2.23700 vs 2.23366. Discovering overfitting after the first two runs have already finished leaves little room to save time.

Simply ranking by validation loss at 20% also failed. At the same 2.2 search-fit budget as random promotion, it raised average final loss by 0.05609 on the optimizer menu and 0.07084 on the rate menu. The model that looks good early can have a poor endpoint. The historical table instead asks how much improvement is usually left for each candidate and when to stop. [Expansion and rank diagnostics](diagnostics.json)

The optimizer probe measured three historical choices at 10%, subtracted each recipe's historical remaining improvement, continued the projected leader with two strikes of patience, and kept the best checkpoint seen anywhere. It picked a recipe outside the six-fit reuse pool in **22 of 48** contexts. An advantage in candidate coverage can look like an advantage in forecasting. The two effects are confounded in this comparison.

The optimizer probe saved 64.12% of time on the 3.30M GELU model and **49.74%** on the 10.82M SwiGLU model. All five book-level losses occurred at 60,000 training bytes. The mean penalty was +0.00874 there, vs −0.01829 at 105,000 and −0.01741 at 180,000. These strata contain different books and eight works apiece. Treat them as leads. [Subgroup and cost checks](contrasts.json)

### When does the original predictor pay for itself?

The estimates above assume a trained controller. For N future searches with mean challenger cost A, reference cost B and setup cost D, the estimated saving is **1 − (D/N + A)/B**. The first nonnegative saving occurs at ceil(D/(B−A)). Halving cost requires ceil(D/(B/2−A)) if that denominator is positive. Apply the formula separately to seconds and training targets and take the larger threshold.

Charging all 576 development fits plus both devices during controller fitting to a single use case gives D = 5,276.73 device-seconds and 1,887,436,800 training targets. The optimizer probe breaks even against six with patience after about 280 decisions. To halve both costs takes **2,313** such decisions on point estimates. The single-rate policy reaches those milestones at 266 and 1,500. A 24-search campaign built from scratch would lose money under that setup. These thresholds extrapolate observed means without an uncertainty guarantee. No historical research or data acquisition is included.

## Can we keep and deploy the best checkpoint?

### Transfer at 25.96M parameters

A larger eight-block SwiGLU decoder made the limitation of the probe clear. We transferred the 10.82M development table unchanged, trained fresh models on the same 24 evaluation works and tested their actual best weights. Each policy got three seeds per book. We ran all six policies independently, with the cost of retaining, restoring, validating and testing the selected checkpoint included. Both references stop each recipe after two missed improvements. The broad reference includes faster AdamW choices the reuse rule sometimes drops. The comparison is conditional on the existing historical bank.

| Policy | Seconds | Training targets, millions | Mean test loss | Change from broad six |
|---|---:|---:|---:|---:|
| Broad six | 62.73 | 9.444 | 1.66859 | — |
| Six selected by reuse | 47.84 | 7.056 | 1.68531 | +0.01673 |
| Three probes, primary | 14.48 | 1.977 | 1.69383 | +0.02525 |
| Single historical choice | 13.99 | 2.082 | 1.66760 | −0.00099 |
| Promote two of six at 10% | 24.56 | 3.302 | 1.72692 | +0.05833 |
| Fixed AdamW at 0.00075 | 6.85 | 0.931 | 1.73680 | +0.06822 |

The three probes saved **76.91%** of time and **79.06%** of training targets against the broad six. The 95% upper loss bound was +0.03632 against that reference and +0.01442 against the reuse rule. Both failed the +0.005 criterion. Only 4 of 24 books cleared both half-cost thresholds with no loss increase against both references. Even the single historical choice, which had the best mean, had an upper bound of +0.00643 against the broad six.

We found a specific pattern. The probe picked Adam at 0.0002 in 69 of 72 decisions. The broad six chose AdamW at 0.0026 or 0.0031 in 65 of 72. At 180,000 training bytes the probe's loss was 1.56692 vs 1.51818. At 60,000 bytes the gap reversed, 1.83957 vs 1.84293. The broad reference's winning recipes and this interaction motivated a separate target-scale calibration and averaging test. The smaller and larger studies changed both scale and deployment, so their difference cannot be attributed to scale alone.

[Protocol](../../docs/retained-checkpoint.md) · [Locked configuration](retained-freeze.json) · [432 decisions](retained-searches.csv) · [Results](retained.json)

### Does averaging the checkpoints fix transfer?

We committed the [fourth protocol](../../docs/averaged-checkpoints.md) after the transfer test, before inspecting results of the 10.82M calibration study. It shares those 26 books, uses the first 180,000 training bytes per work, changes to the 25.96M model, and uses two new seeds. It adds no independent authors. On both seeds raw validation on the two calibration works selected AdamW at 0.0026 with decay 0.075. The primary policy trained that recipe for 1,600 steps and scored both raw checkpoints and averages of the most recent two or three, every 80 steps as available. Raw weights were restored each time. Every method deployed the weights with the best validation loss.

| Method | Seconds per job | Train targets, millions | Mean test loss |
|---|---:|---:|---:|
| Six with patience | 81.767 | 12.510 | 1.599588 |
| Six with patience and averaging | 90.955 | 12.510 | 1.557335 |
| Single calibrated recipe | 28.977 | 4.390 | 1.598717 |
| **Single calibrated recipe with averaging, primary** | **31.510** | **4.390** | **1.577107** |
| Fixed 0.0026 with averaging | 24.194 | 3.277 | 1.577107 |

**The primary test failed.** The calibrated policy saved 61.46% of time and beat six raw trials on all 24 books. But when the six trials could also average weights, they won on all 24 books after averaging over seeds. The primary saved 65.36% of time and 64.91% of training targets at a mean penalty of +0.01977 nats per byte (one-sided 95% upper bound +0.02312). Calibration and fitting are included over 24 jobs for both learned policies. A fixed choice of 0.0026 with averaging gave exactly the same 48 weight hashes as the calibrated policy.

**The selection target changed.** Six raw trials chose 0.0026 in 29 of 48 cases, 0.0031 in 17 and 0.00175 in two. Six averaged trials chose 0.00175 in 44 of 48, 0.0031 in three and 0.0026 in one. All 48 averaged winners used three checkpoints. Both references trained exactly the same number of targets and stopped candidates using the same raw validation criterion. Choosing the recipe on raw validation can miss which recipe benefits most from averaging.

[Freeze](average-freeze.json) · [240 decisions](average-searches.csv) · [Paired statistics and ablations](average.json)

### A validation-only test of the revised selector

The original two calibration books only had raw traces. As a **post hoc diagnostic** we instead enumerated every two-book subset of the 24 evaluation books within each seed, using those two books for calibration and excluding them from the other 22 jobs. Each policy ranks the six recipes by mean minimum validation loss over its two books, with or without averaging. On the remaining books we replay just the selected recipes with the same patience and averaging as the broad reference. We charge both complete calibration searches against 22 broad searches. We never read test scores in this replay.

| Calibration | Recipes kept | Exact match with broad averaged winner | Mean excess validation loss | Training targets saved |
|---|---:|---:|---:|---:|
| Raw | 1 | 4.27% | 0.019792 | 66.71% |
| Averaged | 1 | 91.02% | 0.000255 | 73.60% |
| Raw | 2 | 13.86% | 0.014286 | 43.33% |
| Averaged | 2 | 96.81% | 0.000052 | 50.10% |

An exact match means the same recipe, step and averaging window. We report the mean of the two seed-specific savings ratios, pooling training targets over splits within each seed. The two-recipe rule calibrated with averaging halved training targets in 328 of 552 overlapping splits. Only 201 splits recovered every selection. These are repeated uses of 48 validation panels. They cannot provide a fresh test-loss estimate or measured device time. The single averaged recipe has more room to absorb overhead than the pair. Both are hypotheses for an independent study. [Replay output](average-replay.json) · [Replay code](../../scripts/average_replay.py)

## How to use the predictor

The [frozen selector](predictor.json) describes this study's two model families, two twelve-recipe menus, three training sizes and 1,600-update schedule. Run from the project root.

~~~sh
.venv/bin/python -B -m scripts.overnight_predict --menu optimizer --architecture swiglu --train-bytes 60000 --task flex --seed 42
~~~

For this input the first request trains recipe 0 to step 160. Pass the next call a JSON file with `--observations`. Append one object per request in purchase order with `index`, `pct`, `train` and `validation`. Supply cumulative loss arrays at initialization and each 5% boundary through the requested step. Keep each candidate's optimizer and model state if the next call advances it. The `retrain` action specifies a new seed, configuration and stopping point on the original schedule. Test loss is never an input. For direct deployment use the live checkpoint routines in [the transfer runner](../../scripts/retained_queue.py) and [the calibration runner](../../scripts/cold_queue.py).

## Design decisions and alternatives

| Decision | Other option considered | Reason |
|---|---|---|
| Compare cost at matched final quality | Spend exactly the same time on every policy | Equal spending cannot measure whether the job finishes at half cost. Equal-budget diagnostics isolate some ranking decisions. |
| Test a +0.005 margin and show the zero threshold separately | Treat a nonsignificant difference as a tie | The previous margin defines a small tolerated penalty. Only the stricter bound addresses any mean increase. |
| Lock one selector per task using development works | Pick the best result on the held-out books | The other methods remain diagnostics even if they win. |
| Use one work per author as the unit of analysis | Count seeds, models or fits independently | Repeated trials share text. We average matched differences within each work. |
| Compare fixed and learned duration separately | Shorten the learning-rate cycle for fast runs | Shortening the cycle would also change the training algorithm. |
| Retrain a new model, then test direct checkpoint deployment separately | Assume a winning checkpoint is always reusable | These are different products with different costs. |
| Add a broader six-recipe pool | Test only against the reuse shortlist | The original reference sometimes excluded the winning rate. |
| Charge two calibration works to 24 new decisions | Assume a large historical bank is free | A short campaign tests whether a new user can afford setup. |
| Measure synchronized device time and processed targets | Use trial counts or an assumed FLOP rate | Short runs pay fixed costs. Count actual training targets and evaluation work separately. |
| Use known byte-level menus and local controllers | Add another Qwen selection stage | This isolates training and selection costs. It gives no estimate of frontier-model inference savings. |
| Give the six-recipe baseline checkpoint averaging too | Compare only with raw checkpoints | Both controllers should have access to the same improvement. This changed the larger-model conclusion. |
| Calibrate on the same validation rule used for deployment in a replay | Pick a favorite rate after reading the scores | Repeating every two-book split measures sensitivity to which books were available. This remains exploratory. |

## Evidence and replication

The 62 English Project Gutenberg works comprise 12 development and 24 confirmation authors for the first two studies plus two calibration and 24 evaluation authors for the last two. The first corpus [manifest](../../catalog/overnight-text-20261230/sources.json) and second [manifest](../../catalog/cold-text-20261230/sources.json) identify each source. Each of the 48 held-out authors contributes to only one set of 24. The four studies do not represent 96 independent authors. We used different seeds in the follow-ups. There is no joint inference across studies.

| Study and code revision | Searches | Full or partial fits | Window hours | Window cost estimate | Mean GPU 0 / 1 utilization |
|---|---:|---:|---:|---:|---:|
| [Development and confirmation](compute.json) · `6490f06`, `ae1f0a0` | 1,680 | 8,415 | 8.76 | $38.47 | 90.2% / 89.0% |
| [Larger model](retained.json) · `8e6c265` | 432 | 1,656 | 1.72 | $7.56 | 90.9% / 89.8% |
| [New authors](cold.json) · `4f11c05` | 432 | 1,476 | 0.72 | $3.16 | 86.1% / 84.3% |
| [Checkpoint averaging](average.json) · `5efdc8e` | 240 | 744 | 1.69 | $7.41 | 91.8% / 94.0% |
| Total | 2,784 | 12,291 | 12.89 | $56.60 | 90.3% / 89.5% |

The first study counts 576 development fits, 5,808 search candidates and 2,031 fresh deployments. The three direct-deployment studies include calibration fits where applicable. None of the four queues recorded failed attempts. The archive stores validation curves, synchronized timings, seeds, hashes, decisions, scores, telemetry, the source texts and splits, and an example full checkpoint. Candidate weights used for selection were held in GPU memory. We did not save a separate model file for each fit.

We sampled both NVIDIA A100-SXM4-80GB devices about every 15 seconds. Software was Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and NumPy 2.5.4. Preflight compared eager and captured training, interruption and restoration, interleaved siblings and test evaluation with zero numerical tolerance. The forward pass used bfloat16. The utilization samples do not measure peak FLOP efficiency.

**Cost boundaries.** The time savings refer to summed device time for an executing workflow on a ready GPU, including data loading for trials, early stops, validation, selection and final scoring. They exclude shared staging, preflight, earlier research and archiving. Targets count data processed, not dummy graph setup or FLOPs. Rental estimates for the full study windows use $4.39/hour for both devices. The last GPU sample was at 20:09:58 UTC and the stop was confirmed around 22:53 UTC. At that rate the interval adds roughly $11.9 if continuously billed, separate from the four windows. The provider invoice and time before profiling are outside these estimates.

From a checkout with the repository dependencies and access to the private [snapshot](https://github.com/g4nesh/td-model/releases/tag/overnight-search-2026-12-30), restore the raw data if missing and rerun the checks below. The first command can download the compressed archive. The remaining analysis uses local files and does not launch GPU jobs.

~~~sh
.venv/bin/python -B scripts/experiment_archive.py restore --tag overnight-search-2026-12-30
for study in overnight retained cold average
do
    .venv/bin/python -B -m "scripts.${study}_queue" audit || break
done
for report in overnight_report overnight_effects overnight_explorer retained_report cold_report average_report average_replay
do
    .venv/bin/python -B -m "scripts.$report" || break
done
python3 -B scripts/check_direct_costs.py
~~~

[Original protocol](../../docs/overnight-search.md) · [Frozen files](freeze.json) · [Archive hashes](../../catalog/artifact_snapshots/overnight-search-2026-12-30.files.json) · [Upload verification](../../catalog/artifact_snapshots/overnight-search-2026-12-30.published.json)

The local protocol and both source JSON checks passed. Pytest reported 1,363 passed, 105 skipped, 733 subtests passed and one joblib CPU-count fallback warning. Unittest ran 492 tests with 27 skipped. The locally skipped checks are distinct from the on-device preflight.
