# When early progress reverses

**The hybrid won six decisions, lost one and tied nine against Qwen.** Average final validation loss fell by 0.01103 nats per byte. The paired 95% interval spans −0.03199 to +0.00427. With only eight cells this is encouraging but inconclusive. A uniform one-run draw had lower expected loss than either policy.

[Explore 64 fresh runs offline](explorer.html) · [Primary 128-run study](../gap-match-2026-12-27/README.md) · [Secondary design](../../scripts/gap_stress.md) · [Control exclusion](support.md)

## Why the early favorite failed

These were new seeds on the same books and two width-128 architectures. Within a group, all four candidates used the same data, batches, initialization and cosine schedule. Each ran 3,200 updates of 512 byte targets. We changed the peak rate and crossed the two architectures and books with 65,536 or 524,288 training bytes. The first budget corresponds to 25 nominal passes by the end and the second to 3.125. Sampling was with replacement. Each point below averages eight runs per rate and data size. Lower validation loss is better.

| Peak rate | 25 passes at 20% | 25 passes at end | 3.125 passes at 20% | 3.125 passes at end |
|---|---:|---:|---:|---:|
| 0.00167 | 2.2728 | **2.0058** | 2.1919 | 1.7383 |
| 0.00260 | 2.2402 | 2.1038 | 2.1588 | 1.6668 |
| 0.00410 | 2.1726 | 2.2081 | 2.0828 | 1.6391 |
| 0.00640 | **2.1223** | 2.2335 | **2.0188** | **1.6377** |

* **25 passes.** From 20% onward, training loss fell by 0.8075 on average while validation loss fell by only 0.0642. The gap grew by 0.7433. Twelve of 32 runs ended with worse validation loss than at the cutoff. The two lower rates won all eight menus. Qwen always chose one of the two higher rates. The hybrid did so seven times.
* **3.125 passes.** Training loss fell by 0.5433 and validation by 0.4427. The gap grew by 0.1006. All 32 runs improved. The two higher rates won all eight menus. The mixer preferred 0.0064 in all four groups and the state-space model preferred 0.0041 in all four.
* This matches an overfitting explanation. Reducing the training subset also changes its content and the number of parameters per byte. The design does not isolate repetition as the sole cause.

## Equal-budget decision quality

The 50/50 hybrid averages standardized negative numerical validation forecasts and standardized raw Qwen3-14B choice probabilities. It and the raw ranker use exactly the same four counterbalanced queries per group. The table shows one finisher per group except for the complete audit. The perplexity column averages the penalty relative to each group's best available run.

| Policy | Mean final NLL | Winners | Excess perplexity | LLM tokens |
|---|---:|---:|---:|---:|
| Qwen alone | 1.929383 | 3/16 | 12.85% | 43,940 |
| **50/50 hybrid** | **1.918348** | **6/16** | **11.45%** | **43,940** |
| Numerical training input masked in hybrid | 1.926037 | 6/16 | 12.49% | 43,940 |
| 25% numerical weight | 1.928211 | 4/16 | 12.73% | 43,940 |
| 75% numerical weight | 1.911280 | 6/16 | 10.50% | 43,940 |
| Qwen given numerical hints | 1.919031 | 7/16 | 11.53% | 43,940 |
| Numerical ensemble | 1.900015 | 7/16 | 9.27% | 0 |
| Joint ridge without speed features | 1.886510 | 7/16 | 7.57% | 0 |
| Gap ratio | 1.858630 | 8/16 | 4.32% | 0 |
| 75% gap ratio and 25% Qwen | 1.856118 | 8/16 | 4.06% | 43,940 |
| Highest-rate cosine rule | 1.935566 | 4/16 | 13.65% | 0 |
| Uniform one, exact expectation | 1.904121 | 4/16 | 9.74% | 0 |
| Complete all four | 1.817524 | 16/16 | 0% | 0 |

The hybrid helped the state-space model (−0.02702) and slightly hurt the mixer (+0.00495). Relative to the masked hybrid, adding observed training loss changed three choices. Two improved and one worsened, with a paired difference of −0.00769 and a 95% interval of [−0.02981, +0.00720]. Masking affects only the numerical model. Qwen still has both series. Denser validation of the original hybrid versus raw Qwen choices gave −0.00897 with five wins and two losses. The results are descriptive. The bootstrap averages two seed replicates per cell, then resamples eight cells 10,000 times.

Qwen selected letter A in 60/64 raw calls. With recipe metadata alone, it chose A on all 64 calls. Counterbalancing reduces this source of bias, but differences in averaged probabilities can still be fragile. Its independent numerical arm echoed the first initial validation observation within 0.0001 in all 32 prompts. No Qwen result here establishes performance for other language models or reasoning settings.

[One-finisher comparisons](paired-1.json) · [Two finishers](paired-2.json) · [Observed trajectories](trajectories.json) · [Order and copying diagnostics](diagnostics.json) · [Choices](choices.json)

## Which variations deserve another test?

**For absolute loss forecasts**, the joint ridge model with early speed features removed had the lowest observed validation MAE in both studies, 0.08579 and 0.14359. It keeps the 20% loss and gap, recipe and exposure variables. The gap ensemble scored 0.10703 and 0.17656. With the measured gap masked the ensemble scored 0.10992 and 0.20047. The ridge result was found by comparing many models. A new experiment should lock it before evaluation.

**For ranking**, the gap ratio variant estimates growth proportional to the magnitude of the observed gap plus a 0.02 floor, using a schedule-specific median multiplier from the historical fit. Its gap MAE here was 0.10909 versus 0.28645 for the ensemble and 0.42197 for carrying the observed gap forward. Its validation MAE was relatively high at 0.27855. It can order candidates usefully while missing their exact loss level.

The 75% ratio fusion gave the smallest mean one-finisher loss of the 115 rankings. Its advantage over numerical ratio alone was just 0.00251, with no extra winners. The difference versus raw Qwen has a 95% interval of [−0.16835, +0.01717] before accounting for method selection. Only 48 top-choice patterns were distinct. Treat this as a candidate for replication.

**For a two-run shortlist**, the numerical ratio method kept 11/16 winners with 0.56% mean excess perplexity, versus 8.12% for the hybrid, 11.31% for Qwen and 4.35% for a uniform pair. It also kept all 32 winners in the simpler main study. It uses zero LLM tokens. The matched search policy would consume 60% of complete training targets, including all prefixes. The actual audit ran to completion.

[All endpoint and gap errors](forecast-accuracy.json) · [Fitted predictors](fitted.json) · [Predictions at 20%](issued.json) · [Frozen rankings](gate.json)

## What the budget buys

Each one-finisher primary policy used the same 81,920 updates, 41,943,040 training targets, 9,437,184 fixed evaluation targets and 43,876 input plus 64 output tokens. Raw Qwen took 7.44 warm inference seconds. Issuing the historical numerical family added about 0.009 seconds on the host. Matched costs were 405.17 GPU-seconds each ($0.247 at a hypothetical $4.39 per dual-A100 hour). Individual shares of measured waves gave 407.67 for Qwen and 411.40 for the hybrid. The policies were matched on work and inference, with timing variation reported separately.

With the [same 60/30/10 preference formula](../gap-match-2026-12-27/README.md#equal-compute-and-deployment-costs), the hybrid scored 0.7574 against 0.8395 for Qwen. Lower is better. Exhaustive search scored 0.3000, just ahead of the two-finisher ratio policy at 0.3098 ($0.359 versus $0.591 exhaustive training). The formula normalizes regret within a menu before averaging, so reducing mean absolute loss can still lower the utility of a choice when it misses easy cases or adds inference cost.

The audit consumed 104,857,600 training targets and 969.46 GPU-seconds of training waves. From prefix start through dense replay it took 11.35 minutes, including decision checks, roughly $0.83 under the price scenario. These are accounting estimates. Neither study realized deployment savings during collection.

[One-finisher costs](cost-1.json) · [Two-finisher costs](cost-2.json) · [Measured work](execution.json)

## A simpler baseline for the next test

After inspecting the results, we tried learning a rate preference on one book and applying it to the other. Matching only the training subset size kept 11/16 winners with one choice and 16/16 with two. The corresponding mean excess perplexity was 0.50% and 0%. Ignoring subset size kept 7/16 and 8/16. The [opposite-book check](book-control.json) needs a complete source sweep. The same two books inspired the rule, so this is an exploratory comparison with a different cost structure.

The next test should vary training length and unique data independently, including pairs with the same nominal pass count at different absolute scales. Include new books and another architecture. Freeze the opposite-book rule, ratio shortlist, no-speed ridge, and 75% ratio fusion. Require the fusion to improve on both the numerical method and a counterbalanced language model at equal training budgets. Account for any source sweep and compare against both a uniform pair and completing the full menu.

## Verification

The plan was frozen in 09bfef3 after observing the main study's choice overlap, before examining final outcomes. The [support correction](support.md) excluded five legacy policies before Qwen or suffixes. All 64 candidates remained. Commit fa30ba3 contains all 224 Qwen queries and choices before continuation. All 28 stress-specific checks passed on the pod. The [audit](audit.json) verifies the 369 [pod files](pod-files.sha256), 128 new checkpoints, four reused device profiles, 16 successful training workers, exact replay of 64 train and validation endpoint pairs, and 21,403,648 dense validation targets. Scores and HTML reproduced byte for byte. See the [primary report](../gap-match-2026-12-27/README.md#provenance-and-replay) for hardware, limitations and restoration instructions.
