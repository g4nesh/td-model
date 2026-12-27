# Prospective forecast and search pilot

## Scope and timing

The [freeze](freeze.json) and [training plan](plan.json) were committed in 1f33e9e before running any of the 24 target prefixes. The freeze reproduced all 384 mixture predictions from a previous, post-hoc experiment on WikiText-2. Neither new architecture nor new corpus contributed to its fits. The predictor is the arithmetic mean in NLL space of the prior adaptive alignment and speed integrated against learning-rate area. It sees the planned horizon, peak rate, schedule and five validation measurements at 0%, 5%, 10%, 15% and 20%. It emits 16 subsequent losses in one forecast. No optimizer state, validation examples, model names or other candidates enter it.

| Group | Model | Training text | Updates | Seed |
|---|---|---|---:|---:|
| A | Causal MLP mixer | Tiny Shakespeare | 16,000 | 171000 |
| B | Causal MLP mixer | Pride and Prejudice | 19,200 | 171001 |
| C | Gated exponential traces | Pride and Prejudice | 16,000 | 171002 |
| D | Gated exponential traces | Tiny Shakespeare | 19,200 | 171003 |

Each group has the same initialization and batch stream across six candidates. The three rates come from the default, Qwen3-14B and a seeded nonduplicate draw. Cross each rate with constant or cosine decay after 5% warmup. Each run has 512 training byte targets per update. Primary validation is 32 fixed windows of 64 targets, using the same sampling rule as the prior experiment. Ordered train/validation/test splits are approximately 80/10/10 by byte. The held-out test partition is reserved. Four groups give four selection decisions. The crossed architecture and corpus pairs confound their interaction with duration. One seed per cell limits inference about generalization.

## Decisions sealed before suffix training

The hybrid chooses the lowest predicted endpoint and then the most optimistic remaining endpoint after subtracting the radius. The radius is the prior maximum endpoint error for that schedule plus half the component disagreement. This heuristic has no guaranteed coverage. A separate overlap rule keeps candidates whose lower bound is no higher than the best upper bound. Numerical rankings also retain one, two or three. Ties use ascending candidate ID. Raw and forecast-assisted Qwen each see six or the two screened candidates, with two matched permutations. Digit-constrained greedy decoding returns one endpoint per candidate. Rank by the mean across orders. Report a single finalist and two finalists. Forced formatting means output-token savings partly follow mechanically from the shorter answer.

The live pair per group resumes first. Only after all eight finish can the two audit waves resume the 16 rejected configurations. This deliberately spends the full compute to count missed winners. No results from the audit can change the gate. Any failed or incomplete run blocks scoring. All resulting policy comparisons are paired replays apart from these measured waves.

## Additional comparisons fixed while collecting prefixes

These additions leave the original mixture and search pools unchanged.

* Current loss restricted to cosine candidates tests a simple schedule preference. Schedule-mean remaining change and adaptive schedule residuals use all 24 prior runs and no target labels. A staged comparison retains three by current loss or mixture at 20%, then retains the lowest 50% validation loss for completion. It pays for the intermediate work of the two candidates dropped at 50%.
* Re-evaluate every final checkpoint on all complete non-overlapping validation chunks. First require exact replay of the primary endpoint. Examine both whether the dense winner survived the shortlist and the dense outcome of deploying the choice actually made with the primary metric.
* Separately, give each designer the same default cosine run and one proposal from 16 options. Compare Qwen's original suggestion with a uniform draw, a nonduplicate draw conditioned on Qwen's rate, and a Gaussian-process proposal. The GP uses only centered endpoint profiles from the previous 24 observations. It maximizes expected improvement relative to the uncertain default using a log-rate RBF and schedule covariance, with fixed hyperparameters in [the source](../../scripts/transfer_bayes.py). The independent draw uses a separate draw over the entire shuffled menu, with the same seed as the nonduplicate control. Reuse exact configurations. Score these designs in a separate pool including all proposed recipes, after the frozen primary pool. This is a one-shot historical prior. It receives past outcomes that Qwen does not receive.
* Report exact uniform random-k expectations, order sensitivity and Pareto frontiers. No post-hoc winner is validated by the same comparison.

## What counts as cost

For a panel, let R be the best actual completed loss minus the best loss among all six candidates. Let R₁ be the exact mean regret of a uniformly random single candidate. G counts allocated GPU seconds and T counts Qwen input plus output tokens. The primary score to minimize is

**0.60 × R/R₁ + 0.30 × G/G_full + 0.10 × T/T_Qwen_all.**

Average ratios across the four panels. A zero-over-zero component scores zero. A positive value over zero is undefined. Also evaluate accuracy-first (80/15/5), cost-first (30/60/10) and no separate LLM token weight (60/40/0). These are preference scenarios. Pareto comparisons use unweighted mean regret and cost. Relative byte perplexity excess is exp(R) − 1. Accuracy and monetary value are distinct.

Count each prefix once and only the required fraction of each suffix. Each concurrent training wave incurs two GPU-seconds per elapsed second including launch and waiting. Allocate it in proportion to individual worker elapsed times. Partial suffixes and alternate schedules of work are estimates. Do not add individual overlapping worker times. Include warm Qwen proposal usage for methods requiring that candidate pool and ranking usage only when requested. Also report the marginal cost of ranking an existing pool. Report model loading, warmups, CPU forecasting, profile and dense evaluation separately. USD uses an illustrative $4.39 per dual-GPU hour, with no external API charge. It is not an invoice or a saving on the current pod. Training byte targets and language-model tokens have different units.
