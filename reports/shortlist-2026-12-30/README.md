# Can a shortlist halve the cost of experimental search?

[Explore the results](explorer.html) · [Frozen protocol](../../docs/shortlist-search.md) · [Predictor](../regret-2026-12-29/predictor.json) · [Source catalog](../../catalog/shortlist-text-20261230/sources.json)

**The live trial did not establish a 50% saving at unchanged test quality.** The three-fit shortlist halved training targets during search. Measured search time fell 49.94% versus the six-fit rule, and total time fell 42.82% after one fresh fit and test. Moving down to two fits saved 57.02% overall but added 0.00970 nats per byte. The best lead for the next test is to start with two fits and spend the extra budget on searches showing signs of overfitting.

## Primary result on 12 new works

Each row below used 48 paired searches and 144 test outcomes. We measured all four methods independently on two A100s. Means weight each book equally. Costs are per search plus a fresh training run and test, on warm hardware.

| Method | Test loss ↓ | Search seconds | Total seconds | Warm USD | Total saved vs rule |
|---|---:|---:|---:|---:|---:|
| Six-fit reuse rule | 1.813945 | 44.74 | 52.17 | 0.03181 | — |
| Six-fit Bayesian search | 1.814153 | 44.76 | 52.20 | 0.03183 | −0.07% |
| Three-fit shortlist, primary | 1.818007 | 22.40 | 29.83 | 0.01819 | 42.82% |
| Two-fit shortlist, stretch | 1.823644 | 14.99 | 22.42 | 0.01367 | 57.02% |

The three-fit mean loss penalty was +0.00406 versus reuse and +0.00385 versus Bayesian search. The paired one-sided 95% upper bounds were **+0.01070 and +0.01090**. Both exceeded the frozen +0.005 limit. Bootstrap upper bounds of +0.01102 and +0.01075 lead to the same decision. We cannot rule out a meaningful loss increase. For two fits the corresponding t bounds were +0.01996 and +0.02010. No time ceiling was breached.

The budget arithmetic matters. Three search fits plus one fresh fit consume 4/7 as many training targets as six plus one. A strict 50% end-to-end goal leaves room for **2.5 search fits on average**, before overhead. Even a perfect three-fit shortlist cannot meet it on equal-cost fits.

### Where it failed

The primary picked the same configuration as the six-fit rule in 37 of 48 searches. In six of the 11 disagreements, fresh seeds disagreed on which choice was better. The familiar menu added 0.00657 nats per byte on average and the novel menu added 0.00156. On the latter, the rule comparison met the tolerance but the Bayesian comparison still missed it.

*Man and Nature* accounts for about 90% of the net penalty against the rule. On the familiar menu, the shortlist excluded 0.00040 and selected 0.00062. Its validation loss on one seed climbed from 2.17143 to 2.27631 in the second half. The six-fit rule and the 4.8-fit predictor both kept 0.00040. That choice won on all six matched fresh fits, with average advantages of 0.08457 and 0.09175 across the two search seeds. In a sensitivity check, removing that work reduces the pooled penalty from 0.00406 to 0.00042. The primary estimate retains it.

## What the extra compute buys

At the same three-fit training budget the simple rule choosing the lower rate in each reuse pair had the lowest mean loss on the main tasks. The shortlist beat the grid on ten books with one tie, and beat sequential Qwen and three-fit Bayesian search on eleven books each. The simple reuse rule's advantage over the shortlist did not carry over to the larger block.

| Three-fit policy | Main loss | Main Qwen tokens | Larger loss | Larger Qwen tokens |
|---|---:|---:|---:|---:|
| Simple reuse | 1.816858 | 0 | 1.919140 | 1,484 |
| Frozen shortlist | 1.818007 | 0 | 1.836970 | 1,484 |
| Grid | 1.835393 | 0 | 1.852850 | 1,484 |
| Bayesian | 1.862690 | 0 | 1.893108 | 1,484 |
| Sequential Qwen | 2.009271 | 1,575 | 1.963831 | 3,071 |
| Sequential Qwen with scores | 1.993289 | 2,112 | 1.896142 | 3,608 |

Qwen used real inference and purchased outcomes from the trajectory bank. Token counts include input and output, rounded to whole tokens. Adding scores used 537 more tokens and improved the main three-fit mean by 0.01598, with six book wins and six losses. At six fits the hints worsened the main mean by 0.02086. In the larger block they helped by 0.06769 at three and 0.01149 at six. Numerical selection directly from Qwen's proposed pool cut selection and proposal tokens by 51.7% versus three sequential Qwen choices including proposals. The measured shortlist took 44.71 seconds overall versus an estimated 44.31 for Qwen. Fewer tokens did not demonstrate lower elapsed cost there.

**Do curves help?** At three fits, the 60% predictor reduced mean loss from 1.850580 with current validation to 1.823985. Nine books improved and three tied. But shuffled traces gave 1.824986 and the static shortlist gave 1.818007. Shuffling breaks the final association between rates and curves while preserving the 20% screen. The contrast with shuffled traces was only −0.00100, with a descriptive book bootstrap interval of [−0.00481, +0.00207]. There is little evidence here that aligned curves were essential at this budget.

At **4.8 fits**, keeping all six through 60% and finishing three with the predictor yielded the best main mean, **1.813721**. Current loss gave 1.826442 and static scores gave 1.818007. The predictor matched the six-fit rule's choices 42/48 times and both loss bounds were below +0.005. Total savings were only **16.86%** versus reuse, estimated in replay. In the separate 21.86M live block it saved 17.31% with loss 1.836437 versus 1.834704 for reuse. These are exploratory comparisons across many policies.

## Follow-up replays after the design freeze

**Spend a third fit on close calls.** We [set a 0.02 threshold](../../scripts/shortlist_route.py) on the predicted gap between first and third using the distribution of predictions and search times, before reading fresh losses. That bought a third fit 18 times in 48 searches. It saved an estimated 51.63% overall with loss 1.819083, better than 1.821530 for the expected random allocation of those 18 extra fits. It still missed the quality target. The original shortlist excluded the low rate in the largest failure, so buying its third candidate could never recover that option.

**Reopen the wider search after a reversal.** This idea came from inspecting the failures. Start with two fits. For their final validation winner, measure the rise from its lowest validation loss in the second half to the endpoint. If the rise exceeds a threshold, run the other four reuse candidates and choose the best of all six. We checked that the two completed models were identical to their counterparts in the wider search. Replays charge the two initial fits, only the incremental work and one final retrain and test. They exclude the cost of computing the trigger. Every row below uses the same outcomes that motivated the design.

| Threshold in nats/byte | Expanded on main | Mean search fits | Main test loss | Total savings vs rule | Larger test loss | Larger savings |
|---|---:|---:|---:|---:|---:|---:|
| 0.005 | 16/48 | 3.333 | 1.813997 | 37.94% | 1.847390 | 40.13% |
| 0.020 | 8/48 | 2.667 | 1.814897 | 47.51% | 1.848279 | 54.34% |
| 0.050 | 5/48 | 2.417 | 1.815216 | 51.07% | 1.848279 | 54.34% |
| 0.100 | 3/48 | 2.250 | 1.816886 | 53.43% | 1.848279 | 56.72% |

At 0.05, main mean loss rose by 0.00127 vs reuse and 0.00106 vs Bayesian search. Estimated total cost was $0.01556. In the larger cohort just one search expanded and the penalty vs reuse was **0.01357**. For the [earlier six-work rate study](historical.json) the rule never triggered in 36 searches. It matched the six-fit selection 31 times. Mean validation loss rose by 0.00097. The test difference on 35 available pairs was −0.00017. The alternative for one *Republic* search had never been retrained, so no complete historical test comparison is available.

**Same aggregate budget.** In four batches of 12 main searches, start with two fits each and spend four spare fits per batch. Expanding the largest reversal to six gave 1.814974 and 52.25% estimated savings. Spreading four third fits across the largest reversals gave 1.818209. Randomly assigning one six-fit expansion gives 1.822836 in expectation. Both raw validation loss and the train–validation gap picked exactly the same four searches as the reversal measure. All four came from two books. None of these three signals improved on the initial two fits in the larger block. Batch allocations couple work outcomes, so we make no independent-work significance claim for this comparison.

**Why the larger block failed.** The two-fit start always skipped the third optimizer group. In 11 of 12 disagreements with six-fit reuse, the reference winner was in that omitted group (choice indices 8–11 in [the search ledger](searches.csv)). These cases account for +0.01185 of the +0.01357 mean penalty. Both observed curves can look healthy while an untested optimizer would do better. A reversal alarm alone cannot spot that failure.

**Can a probe fix that?** We replayed a [20% probe of the third group](probe.json) on each of the 24 larger menus. Start with two full fits, buy the probe, then finish four probes in each batch of twelve. This costs 29.6 search fits per batch. Rank the probe against the stronger of the two alternatives at the same 20% checkpoint using validation loss, training loss, generalization gap or validation improvement from 10% to 20%. The resulting test means were 1.841768, 1.844159, 1.843442 and 1.842615, respectively. Random promotion gives 1.844510 in expectation. Early validation roughly halved the excess loss of the two-fit start, but +0.00706 remained. Estimated time savings were 49.90% before any additional synchronization or resume overhead. This follow-up also misses the goal.

**Next live test.** Freeze the 0.05 rule and the equal-budget batch variant. Compare them with a raw-loss trigger, gap trigger, random expansion, two fits, six-fit reuse and GP-EI on new works from a different provider and an independently varied architecture. In a separate multi-optimizer arm, spend 10% on all three group leaders, always finish two, and finish the third selectively. That leaves 0.4 fit equivalents per search on average for promotion and overhead under the 2.5-fit budget. Require the original quality bounds and at least 50% measured end-to-end savings against both references. Count every trigger and report failures by architecture.

## How the comparison works

Each search starts with 12 legal configurations in three groups of four ordered learning rates. Every method returns the completed configuration with lowest final validation loss among the trials it bought. We locked all choices before any fresh test fit. The outcome is mean final test loss from three new initializations of the selected recipe. Lower is better. The unit is nats per byte. A deployment pays for one retrain and test. Repeating it three times measures variability.

* **Six-fit rule.** At 32 or more sampled targets per training byte take the two lowest rates per group. Otherwise take the middle two. Complete all six. The second reference, Bayesian optimization (GP-EI), buys three initial fits and three sequential acquisitions.
* **Three-fit shortlist.** The same reuse rule narrows each quartet to a pair. Use the frozen quadratic regression to predict the difference in final validation loss from learning rate, reuse, width, batch, optimizer and decay features. Buy the predicted winner from each pair. The two-fit version drops the weakest of the three predicted winners in the main comparison. Scores across optimizer bundles are incomparable, so in the larger block it uses the first two groups.
* **Learning curves.** Train five candidates to 20%, advance the three current leaders to 60% and finish two. At the last cut discard the candidate with lowest summed predicted cost of dropping it against the others. Compare that decision with static scores, current validation alone and randomly reassigned curves. For the 4.8-fit variant, run all six through 60% and keep one per pair. The different-optimizer block only allows paired predictions within a group.
* **Language model.** Qwen3-32B chooses one trial at a time from the remaining list. Its optional numerical hint is a predicted penalty for losing a candidate to a random peer in its group. Each decision sees only previous purchases and uses one constrained output token, with thinking off. In the larger block Qwen also proposes one of six possible quartets per group before search, charged equally to every method. This evaluates selection from a limited menu. It leaves unrestricted assistant-led research untested.

## Design choices and alternatives

| Decision | Choice and reason | Alternative and tradeoff |
|---|---|---|
| Transfer | Six novels and six nonfiction works by distinct authors, all new to this benchmark. One familiar rate menu and one with new rates and shuffled groups per book. | More seeds on old tasks would give narrower estimates of repeatability while leaving new-task performance unknown. |
| Training | Each 1.83M causal byte mixer uses 6,400 steps of 512 targets. Separately test a 21.86M mixer at 3,200 steps of 1,024 targets, changing proposals and optimizer settings too. | A full architecture-by-size factorial could isolate scale effects. Here, both blocks use one model family and 64-byte context. |
| Reuse | Rotate 60k, 105k and 180k training bytes across works, four per size. | Using every size on every work would disentangle reuse from text. Treat size breakdowns here as descriptive. |
| Budget | One fit costs 3,276,800 training targets. Compare policies at matched targets within a block and record actual time, tokens and cost separately. | A hard time cutoff could leave an unfinished run. Here, a ceiling miss invalidates a pass and preserves the outcome. Target matching does not guarantee equal FLOPs or dollars. |
| Uncertainty | Average over two search seeds, three deployment seeds and both main menus **within each work**. Use the 12 paired work means and a one-sided 95% t bound. Check 20,000 work-level bootstrap draws. | Counting each seed or menu as a new task overstates precision. A zero-degradation standard is stronger than the pilot's +0.005 tolerance, which permits about 0.50% higher byte perplexity. |
| Operations | Run the central policies independently on warm A100s in randomized order. Replay secondary policies against matched GPU trajectories, charging every requested prefix and Qwen call. | Rerunning all auxiliary policies live would also measure orchestration overhead. Replay time excludes that unmeasured overhead. Shared fresh fits reduce the physical benchmark bill while each policy pays its own cost. |

All texts came from Project Gutenberg. The catalog documents excluded works and the exact 128-byte overlap check across 36 new splits and against 141 earlier splits. Shorter overlap and Qwen pretraining exposure are possible. The frozen predictor uses a prior bank of 880 records from eight historical works, with some repeats. Historical data collection, model fitting, cold starts, data loading and archiving are outside the warm comparison. The price model is $4.39 per two-device hour times single-device seconds divided by 7,200. The recorded wall time for the benchmark includes shared work and evaluation repetitions.

## Audit and reproduction

The queue ran from 02:32:04 to 06:15:43 UTC on 30 December 2026. At the displayed rate this is about **$16.36** for the benchmark, excluding environment setup and time after verification. RunPod showed $0.00/hr for the stopped pod at approximately 06:17 UTC. The two NVIDIA A100-SXM4-80GB GPUs averaged 85.1% and 84.2% utilization over 1,342 samples each, with an 87% median on both. Eight CUDA preflight checks covered pause, continuation, restoration and interleaving. The runtime used Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, BF16 training forward passes, NumPy 2.5.4 and Transformers 4.57.3. Qwen3-32B revision was `9216db5781bf21249d130ec9da846c4624c16137`.

The [study freeze](freeze.json) records source commit `9afa71c` and input hashes. All four worker phases exited successfully. The physical benchmark completed 1,602 search fits, stopped 216 at planned cutoffs and retrained 1,269 distinct selections with seed and context included. Together these consumed 9,706,536,960 training targets. Qwen made 1,368 calls using 842,614 input and 1,368 output tokens. There were 360 live allocations and 1,248 replayed allocations across 24 policies. The 4,824 outcome rows share identical deployments across methods in the same context. Live searches count state hashing. Deployed time includes setup, training, evaluation and test, excluding the archive snapshot and its hash. The snapshot stores inputs, curves, prompts, decisions, telemetry, one complete deployment checkpoint and pinned Qwen weight digests. The external model weights stay out of the download.

[All methods](methods.csv) · [Paired comparisons](pairs.csv) · [Unrounded contrasts by work](contrasts.json) · [Decision ledger](decisions.csv) · [Search records](searches.csv) · [Size breakdown](sizes.csv) · [Seed sensitivity](stability.csv) · [Budget routing](routing.json) · [Post hoc expansions](rescue.json) · [Compute and digests](timing.json)

From the repository root, verify the reported primary and secondary comparisons without GPUs or model weights.

```sh
.venv/bin/python -B -m scripts.shortlist_analysis
.venv/bin/python -B -m scripts.shortlist_stability --verify
.venv/bin/python -B -m scripts.shortlist_route
.venv/bin/python -B -m scripts.shortlist_view
```

For a full audit, restore the [private snapshot](https://github.com/g4nesh/td-model/releases/tag/shortlist-search-2026-12-30) first. The report builder verifies replay decisions, actual inference receipts, state hashes, matching prefixes and all deployment records. Existing measurements must match.

```sh
.venv/bin/python -B scripts/experiment_archive.py restore --tag shortlist-search-2026-12-30
.venv/bin/python -B -m scripts.shortlist_report
.venv/bin/python -B -m scripts.shortlist_rescue
.venv/bin/python -B -m scripts.shortlist_probe
```

The optional historical cross-check uses the [prior snapshot](https://github.com/g4nesh/td-model/releases/tag/regret-search-2026-12-29) and `.venv/bin/python -B -m scripts.shortlist_rescue --prior`.
