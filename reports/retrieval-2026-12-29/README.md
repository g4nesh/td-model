# Retrieval and split forecasts for learning-rate search

[Protocol](../../docs/retrieval-search.md) · [Runner](../../scripts/retrieval_queue.py) · [Frozen policies](../../scripts/retrieval_policies.py) · [Paper](../../paper/main.tex)

## Engineering pilot

One matched 6,400-update fixture per device and width. Timings include setup and checkpoint creation. They exclude the test evaluation. Utilization is the mean of the GPU samples during each benchmark, including startup. This measures the training implementation only. All four original and accelerated terminal states matched at zero tolerance, including sampling, dropout and optimizer state. Each promoted continuation also matched. Both methods used FP32 and the same batch size and LR schedule.

| Mixer width | A100 | Eager seconds | CUDA graph seconds | Speedup | Eager GPU % | Graph GPU % |
|---:|---:|---:|---:|---:|---:|---:|
| 320 | [0](pilots/320/gpu0/comparison.json) | 83.52 | 8.84 | 9.45× | 13.8 | 84.6 |
| 320 | [1](pilots/320/gpu1/comparison.json) | 84.29 | 8.85 | 9.53× | 13.6 | 80.2 |
| 512 | [0](pilots/512/gpu0/comparison.json) | 81.00 | 13.44 | 6.03× | 20.9 | 86.6 |
| 512 | [1](pilots/512/gpu1/comparison.json) | 81.95 | 13.29 | 6.16× | 20.2 | 87.1 |

The pilot used two A100-SXM4-80GB devices, Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and NumPy 2.5.4. The original code sampled and dispatched small batches from the CPU. The accelerated version keeps the corpus on device, stages matching CPU random draws and replays the static gradient computation as a CUDA graph. AdamW, learning-rate changes and the decision to stop on nonfinite values remain outside the graph. We changed these together and cannot attribute the gain to any one component.

## Frozen study

The [first](pair0/freeze.json), [second](pair1/freeze.json) and [third](pair2/freeze.json) pairs form the six-work study. The [larger mixer](scale/freeze.json) repeats only the first pair. The SHA-256 of each freeze matched on both computers before collection. The primary 50/50 blend and all other policies share the same earlier history. This tests transfer to new works, with no refitting between batches. The GPU pilot used synthetic fixtures and contains no evidence about selector quality.

## What worked on the six new books

**Use the blend to replace Qwen's ranking if the agent already proposes candidates. For this one-dimensional menu a fixed grid is the practical baseline.** At width 320 the blend found the validation optimum among all 24 rates in 16 of 24 searches, compared with 10 for the grid and 10 for Qwen. Finding that optimum more often produced almost no improvement over the grid on fresh-seed test loss.

The primary endpoint is the test cross-entropy of an independently initialized fit at the learning rate selected by validation. Units are nats per byte, so lower is better. Each policy had the same 600-second search limit, exactly 39,321,600 training targets in search and a separate 110-second final-fit allowance. No final fit exceeded 10.36 seconds. The figures below average the two seeds and both nested training sizes within each work, then weight all six works equally.

| Ranking or search rule | 60k bytes | 180k bytes | Pooled | Qwen tokens | Estimated USD |
|---|---:|---:|---:|---:|---:|
| Qwen3-32B | 2.06877 | 1.68203 | 1.87540 | 16,689 | 0.07782 |
| Grid of twelve | 1.92730 | 1.68044 | 1.80387 | 0 | 0.07023 |
| Local retrieval | 1.92764 | 1.68125 | 1.80445 | 3,465 | 0.07503 |
| Split forecast | 1.93044 | 1.68030 | 1.80537 | 3,465 | 0.07501 |
| Equal rank blend | 1.92764 | 1.67959 | 1.80362 | 3,465 | 0.07503 |
| Protect low rate | 1.92660 | 1.67959 | 1.80310 | 3,466 | 0.07502 |
| Same fixed groups, Qwen | 2.21800 | 1.68172 | 1.94986 | 12,043 | 0.07591 |
| Same fixed groups, blend | 1.92804 | 1.67957 | 1.80381 | 0 | 0.07342 |
| Same fixed groups, early validation | 2.22596 | 1.68172 | 1.95384 | 0 | 0.07327 |

Qwen proposed rates for each adaptive policy. The blend averaged the two predictors' ranks at 20% progress. The grid and fixed groups needed no proposal calls. The best observed mean among 17 methods came from protecting the lowest rate under high reuse. Its 0.00052 advantage over the prespecified blend is exploratory. It needs a new test before replacing the primary method.

| Blend minus comparator | Mean | 95% paired book interval | Wins / ties / losses |
|---|---:|---:|---:|
| Qwen ranking | −0.07178 | [−0.11453, −0.03172] | 6 / 0 / 0 |
| Grid | −0.00026 | [−0.00338, +0.00290] | 3 / 1 / 2 |
| Retrieval | −0.00083 | [−0.00229, +0.00002] | 2 / 3 / 1 |
| Split | −0.00175 | [−0.00480, +0.00111] | 3 / 1 / 2 |

These intervals are descriptive. There are six works and five authors. Giving each author equal weight reduces the mean gap against the grid to −0.00006. The 60k and 180k prefixes imply 54.6 and 18.2 training targets per byte. Changing the prefix also changes text content. The design cannot isolate reuse as a causal mechanism. Montaigne has six repeated spans of at least 128 bytes between validation and test. No audited cross-split match of that length touched a training prefix. Neither dataset size nor seed replication multiplies the count of independent books.

### Where the gain comes from

On the same 120 fixed groups of four, the blend retained the eventual validation winner 113 times. Qwen and early validation each retained 45. Qwen and the early metric were particularly vulnerable to candidates that started fast on the shorter prefix. At 180k the difference in final test loss between Qwen and the adaptive blend fell to 0.00243, from 0.14113 at 60k.

A strong alternative explanation is that the selection rule mostly identifies which part of the rate range to search. After examining the first four works we took the two lowest rates in each fixed group for 60k and the middle two for 180k. Ten complete fits selected the same final rate as the fixed-group blend in 24 of 24 contexts, including 8 of 8 on the remaining two books. Intermediate choices matched 107 of 120 pairs. The rule matched the adaptive blend in 13 of 24 contexts. The [ten-fit replay](../../scripts/retrieval_shortcut.py) uses shared final tests and excludes CPU selection time. Its estimated cost of $0.05948 per context is 19.0% below the fixed-group blend. This is a post hoc control.

### What the prices mean

Each policy pays for its own measured training segments, estimated checkpoint overhead, scoring, LLM calls, one fresh fit and test, even where identical calls or fits were cached. Warm GPU-equivalent cost is (search seconds + deployment seconds) × $4.39 / 7,200. The local Qwen model has no per-token fee. Dropping 20 ranking calls while keeping five proposal calls saved 79.2% of model tokens and 3.6% of estimated cost. Relative to the grid the blend cost 6.8% more. For a loss-plus-cost objective, minimize test loss + λ × USD, with λ in nats per byte per dollar. The observed crossover against the grid is about 0.0533. The loss difference is small enough that even the direction is uncertain.

The three physical measurement windows from search to last deployment totaled 3,454 seconds on a two-A100 pod, about $4.21 at the displayed rate. They cover 576 candidate runs, 1,347 unique Qwen calls and 86 fresh deployments for 408 decisions. This excludes time between windows, profiling, archival, and any additional time the pod remains on. The [main summary](main/summary.json) and [per-decision records](main/decisions.json) retain the breakdown. The [locked source](https://github.com/g4nesh/td-model/commit/b31d5f37fb96d8ea9d9d769d0a87ac41d3230cec) binds the three cohorts and the larger mixer.

## Did the advantage scale?

We compared the same two books, Bleak House and Jane Eyre, at both widths. Each row covers eight contexts with the same search and deployment seed labels. Each method used the entire 12-fit search allowance. The final column gives the blend's estimated cost for one search and fresh fit.

| Parameters | Qwen test | Grid test | Blend test | Blend − Qwen | Blend − grid | Blend USD |
|---:|---:|---:|---:|---:|---:|---:|
| 1,825,280 | 1.72865 | 1.69678 | 1.69258 | −0.03607 | −0.00421 | 0.07499 |
| 4,483,328 | 1.74139 | 1.68999 | 1.68948 | −0.05190 | −0.00051 | 0.11459 |

At the larger width the blend gained 0.10438 over Qwen at 60k but trailed by 0.00057 at 180k. Averaged across both sizes it used 3,462 Qwen tokens versus 16,701, saving 2.5% in estimated cost. The grid cost $0.10717 versus the blend's $0.11459. The exploratory ten-fit rule matched all eight fixed-group blend choices, with test loss 1.68999 at a modeled $0.09080. The lowest exploratory loss, 1.68900, came from keeping both predictors' winners. This same rule underperformed the frozen blend on the main six works. The ranking of variants was unstable.

The [larger comparison](scale/summary.json) ran 192 search fits, 455 unique Qwen calls and 26 fresh deployments. The longest fit and test took 14.78 seconds. The measurement window of 1,658 seconds cost about $2.02. Together the main and width checks covered 768 search fits, 1,802 Qwen calls and 112 distinct deployments. Across 517 ten-second samples per GPU including transitions, utilization averaged 78.9% and 79.8% with a median of 89% on both. The larger-width check repeated two training sources. It cannot establish transfer to a different model family, arbitrary hyperparameter searches or frontier-scale training.

[All 17 strategies and their costs](comparison.csv) · [Validation-only diagnostic](frontier.md) · [Rate rule decisions](shortcut.json) · [Offline interactive comparison](explorer.html)

## If search has to stop early

The [follow-up](../../docs/retrieval-limits.md) locked 1,632 decisions before testing and ran 179 distinct fits on new deployment seeds. None exceeded the reserve. We reused the original six works, search trajectories and test splits. Each adaptive proposal still assumed a full twelve-run allowance. Results at smaller budgets answer what happens on interruption. They do not measure replanning for a shorter search.

| Cap in full fits | Qwen | Sequential grid | Adaptive blend | Fixed-group blend | Rate rule | Rule USD |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2.07026 | 1.85515 | 1.88334 | 1.85515 | 1.80443 | 0.02169 |
| 6 | 2.01237 | 1.80488 | 1.84591 | 1.80453 | 1.80236 | 0.03782 |
| 9 | 1.95731 | 1.80453 | 1.81116 | 1.80213 | 1.80093 | 0.05405 |
| 12 | 1.87546 | 1.80346 | 1.80220 | 1.80090 | 1.80090 | 0.05943 |

All strategies had the same caps. Screening used 2.4, 4.8, 7.2 and 12 fits because only whole groups counted. At six, for example, the adaptive blend cost $0.03319, Qwen $0.03431 and the sequential grid $0.03784. The rule spent 3, 6, 9 and 10 fits with no Qwen calls or CPU decision charge. See [all loss, token and dollar comparisons](limits.csv) and the [book-level estimates](limits.json). The main 12-fit results and the last row above use different deployment seeds.

**The proposal order matters.** At six fits, changing from adaptive proposals to fixed groups improved the blend by 0.04138. The fixed blend beat the sequential grid by 0.00035. Both blends used the same training targets. Qwen ranking had higher loss than the adaptive blend at all four caps. There is little evidence here that the adaptive proposer earns its cost on a one-dimensional menu.

**The best cost lead is a six-fit rule.** At 60k, fully train learning rates 0.00024, 0.00115, 0.00062, 0.00145, 0.00040 and 0.00088. At 180k use 0.00115, 0.00225, 0.00145, 0.00350, 0.00088 and 0.00180. Select the lowest final validation loss and retrain once. This is the first three fixed groups, with two rates kept in each. Against the adaptive 12-fit blend, estimated cost fell 49.6% and mean test loss rose 0.00017. Against the 12-fit grid, estimated cost fell 46.1% and mean test loss fell 0.00110. These are cross-budget comparisons. The rate rule was developed on the first four books. On the two remaining books it beat the 12-fit blend by 0.00451 on average. The right next test is a fresh collection, ideally with multiple interacting parameters and an announced budget. The small observed differences do not establish equivalence.

## Design decisions and alternatives

| Decision | Alternative considered | Reason |
|---|---|---|
| Freeze both predictors and average ranks equally | Tune the weights on the six works | Keep a prespecified comparison while reporting all alternatives |
| Compare two nested text sizes | Vary the number of optimization steps | Separate training duration from the amount of available data |
| Use one fixed menu and an adaptive proposer | Compare the two end-to-end agents alone | Distinguish failures of ranking from differences in proposals |
| Use the same two books at both widths | Add unrelated large-model examples | Keep text, sizes and seed labels matched |
| Charge each decision and share identical evaluations | Run a separate copy of every identical test | Preserve the budget comparison without redundant training |
| Separate the budget replay and reuse rule | Treat exploratory results as confirmatory | Keep the new seeds distinct from new datasets |
| Run CUDA graphs with exact reference checks | Increase batch size or change precision | Maintain the original learning problem |
| Keep complete pod results and one verified Mac archive | Keep the loose checkpoint tree plus copies | Minimize storage and preserve recovery |

## Reproduction

The compact report can be checked from this checkout. The validation frontier and the shortcut reconstruction require the archived training records.

```sh
.venv/bin/python reports/retrieval-2026-12-29/verify.py --paper
.venv/bin/python reports/retrieval-2026-12-29/explore.py
```

For a separate regeneration from the raw archive, choose a new empty output directory for each analysis. Keep the original study in place.

```sh
root=runs/retrieval-2026-12-29
.venv/bin/python -m scripts.retrieval_frontier "$root" reports/regenerated/frontier
.venv/bin/python -m scripts.retrieval_shortcut "$root" reports/regenerated/shortcut.json
.venv/bin/python -m scripts.retrieval_limits_report "$root" reports/regenerated/limits
```

## Archive and elapsed compute

The [private release](https://github.com/g4nesh/td-model/releases/tag/retrieval-2026-12-29) contains 24 archive parts and two manifests. The [publication receipt](../../catalog/artifact_snapshots/retrieval-2026-12-29.published.json) confirms that GitHub's SHA-256 digests and byte counts matched all 26 files.

The [snapshot manifest](../../catalog/artifact_snapshots/retrieval-2026-12-29.json) covers 6,805 files totaling 35,903,075,867 bytes, including 1,233 checkpoint paths. The count includes preflight fixtures and hard links stored with independent contents. For this study there were 768 search fits, 112 distinct deployments for the main and larger models, and 179 additional reduced-budget deployments. That is 1,059 study fits. The extra test seeds and policy replays do not create new training corpora. The 24 compressed pieces occupy 32,537,875,907 bytes. [Verification and utilization](verification.json) record both the archive digest and the measured GPU samples. The Qwen weight cache is excluded. Use the pinned revision and weight receipt for reproduction.

From the first ten-second GPU sample at 03:19 UTC to the final budget audit at 04:59 UTC on December 29, the job spanned about 101 minutes. At $4.39 per pod hour that interval is about $7.37 for both GPUs combined. This includes time between phases. It excludes earlier provisioning, profile runs, transfers, later idle time and storage. This estimate answers how much the measurement interval cost. The per-policy numbers describe what a single warm search would have cost. They should not be added to this total.

Both GPU queues returned success. Local checks passed for both source catalogs, protocol structure, 1,170 pytest cases with 92 skips, the unittest suite (328 total, 14 skips), four first-study paper tests, and the exposure and retrieval paper verifiers. The CPU environment emitted a physical-core detection warning and fell back to logical cores. GPU equality was checked separately on both A100s at both widths. No inference about general training simulation follows from the restoration checks.
