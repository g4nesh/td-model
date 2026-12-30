# Can a smaller search pay for itself?

**30 December 2026 · Transformer experiments on two A100 SXM 80 GBs**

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
