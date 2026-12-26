# How close was the forecast after 5% of training?

**The new forecast landed within 1% of recorded endpoint perplexity on 134 of
194 Marin runs at familiar model sizes.** The previous forecast did so on 125.
When all 1.2B-parameter models were excluded from fitting and development, the
new forecast missed by more than 5% on all 38. At present the useful scope is
estimating the end of another run in a familiar sweep.

[Open or download the offline replay](replay.html) and use **Reveal actual** to
compare each forecast with the recorded values. Switch evaluations to see the
size test. Every case is included in source-ID order. The two panels overlap
in source records and use separately fitted models. Do not add their counts.

These are retrospective development results. The outcomes were available in
earlier work. The 1%, 2% and 5% tolerances illustrate different use cases.
No acceptance threshold was set for prospective deployment.

## What changed

For a query at update 5,000, the model now sees whether that means 50% of a
10,000-update run or 5% of a 100,000-update run. The new tree ensembles add
exactly one input, the requested step divided by the supplied horizon. This
makes relative position explicit. A tree can split directly on this value.
The old models already received both numbers separately. No new observations
become visible. This is a simple time feature, with no learned schedule model.

All four models use the same ExtraTrees settings, fitting seeds 17, 29 and 43,
cases, and requested positions of 10%, 25%, 50%, 75% and 100%. Each query uses
the first logged coordinate at or after its requested position. The two history
models use measurements through 5% only. Grouped MAE averages within related
runs first, then across groups. Perplexity hits count individual runs using
the absolute value of exp(predicted loss − recorded loss) − 1.

| Marin C4 validation loss | Endpoint MAE | Five-point MAE | Within 1% at end | Within 1% at all five |
| --- | ---: | ---: | ---: | ---: |
| Recipe, raw time | 0.012977 | 0.029046 | 107/194 | 17/194 |
| Recipe and history, raw time | 0.011463 | 0.028819 | 125/194 | 11/194 |
| Recipe, relative time | 0.012039 | 0.029326 | 110/194 | 14/194 |
| **Recipe and history, relative time** | **0.009998** | **0.028780** | **134/194** | **17/194** |

The development-selected model reduces endpoint MAE by **12.8%** over the
previous history model and **16.9%** over the matched relative-time model
without history. Mean absolute improvements in nats/token were 0.001465
and 0.002040, with descriptive 95% intervals of [0.000236, 0.002954] and
[0.000713, 0.003481]. The gain over the previous history model occurred in
71 of 121 groups. Its run-level 95th percentile absolute error fell from
0.05773 to 0.03949. The median absolute relative perplexity error was 0.61%.
At the wider 2% and 5% tolerances it hit 172 and 188 endpoints, respectively.

**The intermediate forecasts remain the weak point.** The new model's errors
at the five requested positions were 0.03796, 0.04447, 0.03225, 0.01922
and 0.01000. The five-query improvement over the old history model was only
0.000039, with an interval of [−0.000728, 0.000734]. A run must get every
point right for the strict joint hit count, so this is a harder criterion.
At 2% the new model hit all five on 61 runs. At 5% it did so on 131.

The [complete comparison](progress.json) uses 10,000 paired group-bootstrap
draws, seed 20261122, conditional on the fitted ensembles. It supplements the
runner's 2,000-draw comparison against the original configuration baseline.
The resampling does not account for selecting this change after inspecting
earlier outcomes, refitting, or unknown dependence. Treat these intervals
as descriptive. The exact old tree MAEs reproduced in this new comparison.

## Where it breaks

We excluded every 1,208,845,824-parameter run from both training and model
selection. The largest model available to fit the predictor had 537,461,760
parameters. The same relative-time history model won development selection.
This gives a direct stress test of the deployment choice.

| Model | Endpoint MAE, nats/token | Five-point MAE | Endpoints within 5% perplexity |
| --- | ---: | ---: | ---: |
| Recipe, raw time | 0.15351 | 0.12128 | 0/38 |
| Recipe and history, raw time | 0.14863 | 0.12379 | 1/38 |
| Recipe, relative time | **0.13083** | **0.12051** | 0/38 |
| Recipe and history, relative time | 0.13802 | 0.12542 | 0/38 |

The selected forecast overestimated loss on 37/38 runs. Median absolute
relative perplexity error rose to **14.21%**. Adding history increased MAE
relative to its matched control in 22 of 23 groups. Ten runs also exceed the
longest training horizon of 81,919 updates, with 0.19149 endpoint MAE. Error
remained high at 0.13013 on the 28 within that range. Changes in recipe mix,
scale and horizon are entangled. The historical records cannot establish a
unique cause. Trees returning averages of seen targets are a poor fit for
extrapolation when a new size systematically lowers loss.

Both evaluations use the same 1,066 of 2,507 Marin runs with at least two
measurements by 5%. This selects for frequent logging. The earlier grouped
split has 592/280/194 runs in training/development/test and 358/119/121
groups. The size split has 768/260/38 runs and 432/143/23 groups. The
supplied horizon is the last recorded step. Completion of the intended
schedule remains unknown. Perplexity is a transformation of the same
recorded validation loss. KL divergence was not measured.

## Did a completed small model help?

The [paired replay design](design.md) was committed before fitting on the
previously exposed WikiText-2 sweep. We verified 96 unchanged continuations,
collapsed the two identical controls per parent, and excluded all 192
intervened branches. This gave 24 small/large pairs across 12 LR × weight
decay combinations. Validation covers 128 fixed windows of 256 target bytes.
All endpoints are at the planned 1,000 updates. Each history model sees only
step 50 of the target, at the end of warmup. The two sizes share the sampler
seed and training batches. The seeds vary with recipe. The two scales have
different initialization and dropout draws.

| Endpoint MAE, nats/byte | Hold out one recipe | Hold out an entire LR |
| --- | ---: | ---: |
| Average at same LR, or interpolate/extrapolate in log LR | **0.01787** | **0.05746** |
| Recipe ridge | 0.02651 | 0.06181 |
| Recipe plus early target loss | 0.03000 | 0.11445 |
| Also include batch loss and gradient/weight norms | 0.03180 | 0.12997 |
| Predict directly from recipe, early loss and small curve | 0.02896 | 0.13293 |
| Learn the difference from that small curve, same inputs | 0.03043 | 0.13910 |

The difference model beat its matched direct control on only 4/12 recipe
combinations in the first panel and 3/12 in the second. Swapping the small
seed during fitting and prediction slightly improved both models. The
average absolute gap between two large-run repeats was 0.02205, ranging
up to 0.08385. This is a reference for variability, not a noise floor.
On held-out rates the recipe ridge was slightly better than lookup across
all five queries (0.02807 vs 0.03013). [All 12 methods and errors](paired.json)
are included. Both sizes occur in fitting, with only 18 or 22 training pairs.
This small ridge pilot cannot rule out other ways of using a small model.

The archived smaller parents took 893.39 seconds of training and evaluation
in total and the larger ones 817.02 seconds, excluding branch continuations
and setup. Buying new anchors has no demonstrated cost advantage here.

The separate [original Marin receipt audit](marin.json) also compares the
two old methods on 17 sets of comparable choices, linked into seven groups.
The mean gap between the selected and best recorded recipe fell from
0.00514 to 0.00370 nats/token with history, but pairwise ordering accuracy
fell from 71.3% to 69.1%. Ranking was exploratory and does not replace the
forecasting objective.

## The next proof to run

1. **Freeze a familiar-size endpoint test.** Use a compatible model size,
   metric, tokenizer, validation set and planned horizon. Reserve new
   recipe combinations with repeats. Record all launches, including failures.
   Confirm input compatibility before using a saved Marin model. A new local
   byte-level workload needs its own historical training set.
2. **Seal one forecast per run at 5%.** Save predictions for all five queries
   from the old history model, the new relative-time model and its matched
   recipe-only control. Hash the predictions before training continues. Run
   every target to the planned end for validation. Choose a practical error
   tolerance from repeat variability and the recipe differences that matter.
   Report the endpoint first, plus tail errors and all-five accuracy. Set the
   number of independent recipes using pilot variance and available compute.
3. **Test scale separately.** Fit a smooth parameter-count and token-budget
   scaling law on smaller sizes. Compare the law alone, the present tree and
   a model that predicts deviations from the law. Give each the same known
   schedule and prefixes. Hold out the next size with overlapping token
   budgets first, then change duration. A systematic overshoot motivates
   this experiment but does not guarantee it will work.

No prospective training, savings, novel mechanism or general simulation claim
is made. [Reproduction and verification](reproduce.md) covers commands,
data hashes, computation and artifact restoration.
