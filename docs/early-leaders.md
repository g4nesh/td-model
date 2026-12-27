# When should we trust an early training lead?

_A project proposal for predicting overfitting in data-limited language models_

**Recommendation.** Test the two-run shortlist again. Keep automatic stopping off. One variant kept the winning learning rate in 31 of 32 shortlists, but the primary overfitting predictor raised 21 false alarms for three real events.

A team testing four learning rates can afford to finish only one or two. At 20% of training, should it keep the current leader or back a slower run? We tested whether early training and validation losses improve that decision beyond what the training recipe already tells us.

### The decision test

We trained 128 new byte-level language models in 32 four-way comparisons. Each group shared starting weights and batches across rates. We locked the predictions before continuing any run. We then finished all four candidates to measure what each decision would have missed.[^1]

| Selection rule | Final loss | Regret | Top 1 | Top 2 |
|---|---:|---:|---:|---:|
| **Reversal blend** | 1.72454 | 0.02788 | 17/32 | 20/32 |
| Gap ratio | 1.71979 | 0.02313 | 16/32 | 22/32 |
| 75% ratio + 25% Qwen | 1.71454 | 0.01788 | 18/32 | 23/32 |
| Qwen3-14B | 1.73261 | 0.03595 | 9/32 | 18/32 |
| Early leader | 1.72962 | 0.03296 | 12/32 | 21/32 |
| Fixed exposure rule | 1.72189 | 0.02523 | 22/32 | 27/32 |
| No explicit reuse feature | 1.70627 | 0.00961 | 19/32 | 27/32 |
| Separate train and gap fits | 1.71052 | 0.01386 | 14/32 | 31/32 |

> Lower loss is better. Regret is excess final validation loss over the best rate, in nats per byte. The two loss columns use one finisher. Top 1 and Top 2 count how often the winner survived selection. The last two rows are exploratory findings from 19 frozen policies.

### The primary method missed its target

We required lower mean regret than all five controls. The blend beat Qwen and the early leader on average, but lost to the other three. Its advantage over Qwen was 0.0081 nats per byte. A descriptive 95% resampling range ran from a 0.0324 disadvantage to a 0.0454 advantage.

The strongest one-run variant used paired losses without explicit pass counts. It also had the smallest mean absolute endpoint error among the eight new variants, 0.0683 nats per byte. With two runs, forecasting training loss and the validation gap separately worked best.

## Overfitting and losing the lead are different events

We counted **overfitting** when validation loss finished more than 0.01 nats per byte above its 20% value as training loss fell. A **lost lead** means the early favorite finished more than 0.01 behind the best rate. Fifteen leaders lost by that margin. Only one met the overfitting definition. The other 14 lost ground relative to a competitor without crossing that threshold.

### Why exposure matters

A nominal pass equals training targets divided by training bytes. We sampled with replacement for 2,560 or 5,120 updates. At a fixed pass count, longer runs had twice the source text. We used two new novels, Moby Dick and Middlemarch, two familiar architectures and two seeds per setting.[^2]

| Training data | Events | Lost leads | Early regret | Blend regret |
|---|---:|---:|---:|---:|
| 5 passes | 0/64 | 2/16 | 0.00400 | 0.01051 |
| 20 passes | 3/64 | 13/16 | 0.06192 | 0.04525 |

> Early regret uses the 20% leader. Training subsets differ in length and content. The comparison cannot isolate the causal effect of repetition.

In the strongest rescue, a state-space model on Moby Dick led at a learning rate of 0.00410. Its training loss fell from 1.869 to 1.112 while validation rose from 2.045 to 2.076. The blend chose 0.00167, which finished at 1.926. Its worst mistake came on a Middlemarch mixer. The same low rate finished at 2.018, far behind the winning 0.00410 at 1.788.

### The alerts mostly reflected the recipe

The blend gives 50% weight to interpolation across historical rates and exposures, 25% to regression and 25% to similar runs. It uses five paired loss readings through 20%. Only 12 of 192 historical runs met the event definition, all from the same architecture at 25 passes.

All 24 alerts matched a simple rule. Flag state-space models at 20 passes and rates of at least 0.00260. All three events occurred in one setting. Risk estimates had a mean squared error of 0.1015, worse than predicting the historical event rate for every run (0.0244).

### Could we predict when deterioration would start?

We also forecast the first of two consecutive checks meeting both loss conditions. None of the 128 runs met that definition. All three runs flagged at the end were below the threshold at the preceding check. This experiment cannot establish timing accuracy.

## What would a shortlist actually save?

Screening four candidates at 20% costs 0.8 full runs. Finishing one adds 0.8. Any such policy spends 40% of exhaustive training targets. Finishing two spends 60%. A rule that uses only the recipe can skip screening and spend 50% to finish two.

| Strategy | Targets (M) | LLM tokens | Cost ($) | Regret |
|---|---:|---:|---:|---:|
| Direct exposure, one | 62.91 | 0 | 0.36 | 0.02523 |
| Reversal blend, one | 100.66 | 0 | 0.58 | 0.02788 |
| Ratio and Qwen, one | 100.66 | 88,256 | 0.59 | 0.01788 |
| Qwen alone, one | 100.66 | 88,256 | 0.59 | 0.03595 |
| Direct exposure, two | 125.83 | 0 | 0.72 | 0.00663 |
| Separate fits, two | 150.99 | 0 | 0.86 | 0.00046 |
| Complete all four | 251.66 | 0 | 1.43 | 0.00000 |

> Projections for 32 decisions allocate measured training time by stage and add warm inference at $4.39 per dual-A100 hour. They exclude setup, model loading, CPU, idle time, audit and historical training. We actually completed all runs.

The separate fits retained 31 winners versus 27 for the fixed exposure rule. The extra screening cost about $0.15 across the grid. A rule we derived after seeing the results used only architecture and exposure and retained all 32 winners. It needs a fresh test before anyone relies on it.

### What Qwen contributed

The gap ratio model projects how far validation loss will pull away from training loss. Adding Qwen reduced its one-run regret from 0.02313 to 0.01788. The hybrid and Qwen alone shared four queries per group. We averaged probabilities across balanced orders as planned. Qwen favored A in 115 of 128 calls. This result is specific to one forced-choice prompt.

### Where this fits in prior work

Earlier work ranks partial curves, predicts loss across schedules and models performance crossovers under repetition.[^3] Our question is whether an early measurement is worth buying. The 192 historical runs used 576.7 million training targets. If those traces must be collected from scratch, cheaper allocation methods deserve the same budget.[^4]

## Proposed next study

**Decision requested.** Fund a measurement pilot capped at eight A100 GPU-hours. Use it to profile the new models and check validation noise. Price the full replication from measured throughput before committing more compute.

### Test whether the curves change the decision

Freeze the two strongest variants before collecting fresh outcomes. Test the separate fits against a simple rule for rates 0.00167, 0.00260, 0.00410 and 0.00640. At five passes, keep the two highest rates. At 20 passes, keep the middle two for the mixer and the lowest two for the state-space model. That rule fit all 32 decisions here but only 13 of 16 when mapped back to the earlier low- and high-reuse trials.

Also fit two selectors on identical historical runs. Give one only the recipe and the other the five paired loss measurements as well. This tests the value of observing progress with model capacity and training history held fixed.

| Stage | Work | Stop condition |
|---|---|---|
| Profile | Measure runtime, checkpoint fidelity and validation noise on development text. | Revise the probe if it cannot resolve 0.01 nats per byte. |
| Freeze | Fix rates, seeds, feature sets and all decision rules. Log predictions at 20%. | Invalidate any split used to tune the predictor. |
| Test | Compare direct selection, early validation, successive halving and both fitted selectors. | Drop the extra screening if a cheaper method matches it. |

### A decision that could end the project

First repeat the four-rate test on new books with the same architectures. If it passes, target eight held-out corpora spanning prose, code and technical text, two unseen model families and three exposure levels. Two seeds and four rates give 768 candidate runs in 192 decisions. Define the new families’ recipe controls on development data. Retain an untouched test split for the selected checkpoints.

**Proposed success criterion.** Require at least 20% lower mean excess loss than the strongest equal-cost control, improvement on at least six of eight corpora, and lower measured GPU cost than exhaustive search within 0.005 nats per byte of its test loss. Charge inference and historical data collection separately. Report results with and without reusable history.

A positive result would justify a shortlist tool for data-limited training. Automatic stopping and general training simulation remain separate research questions.

[^1]: Ganesh Talluri, TD Model, [prospective protocol](https://github.com/g4nesh/td-model/blob/f9b947a9024a46c74d543dd5a37e6875a9ca4189/scripts/reversal.md), [sealed rankings](https://github.com/g4nesh/td-model/blob/3d3c854d748244213e15f5b7b8e5a2b55aa257b0/reports/reversal-2026-12-27/gate.json) and [audit report](https://github.com/g4nesh/td-model/tree/main/reports/reversal-2026-12-27), December 27, 2026. Private project records.
[^2]: Herman Melville, [Moby Dick](https://www.gutenberg.org/ebooks/2701), and George Eliot, [Middlemarch](https://www.gutenberg.org/ebooks/145), Project Gutenberg editions. Training used a 346,880-parameter causal mixer and a 429,312-parameter state-space model.
[^3]: Martin Wistuba and Tejaswini Pedapati, “[Learning to Rank Learning Curves](https://proceedings.mlr.press/v119/wistuba20a.html),” ICML (2020), 10303–12. Kairong Luo et al., “[A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules](https://arxiv.org/abs/2503.12811)” (2025), abstract. Justin Lovelace et al., “[Prescriptive Scaling Laws for Data Constrained Training](https://arxiv.org/pdf/2605.01640#page=9),” COLM (2026), 9–10.
[^4]: Jihao Andreas Lin et al., “[Successive Halving with Learning Curve Prediction via Latent Kronecker Gaussian Processes](https://arxiv.org/pdf/2508.14818#page=4),” AutoML non-archival track (2025), 4.
