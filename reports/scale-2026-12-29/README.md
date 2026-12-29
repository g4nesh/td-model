# Six fits per search

[Paper](../../paper/search-scale-2026-12-29.pdf) · [All methods and paired book comparisons](explorer.html) · [Mean results by policy](methods.csv) · [Decision ledger](decisions.csv) · [Book-level contrasts](summary.json) · [GPU timing](timing.json)

**Use the six-fit rule as a cheap baseline for a known learning-rate menu.** On six new novels it beat direct Qwen3-32B on every book average. A Gaussian process with expected improvement (GP-EI) came within 0.00089 nats per byte. When Qwen could choose among eight optimizer, batch and decay combinations on two other works, direct Qwen achieved the lowest loss of 21 policies. No strategy dominated both settings.

### Fresh-seed test loss

Lower is better, in nats per byte. Results in different rows cover different tasks. Compare strategies horizontally. The grid follows the original order on the novels and balances the binary factors on nonfiction. The hybrid gives equal weight to retrieval and split ranks.

| Search | Six-fit rule | Hybrid | Qwen direct | Qwen ranking | Grid | GP-EI | Successive halving | Hyperband variant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rates, 1.83M | 1.73807 | 1.74993 | 1.80219 | 1.88756 | 1.74307 | 1.73895 | 1.89014 | 1.78941 |
| Joint, 1.83M | 1.75124 | 1.75629 | 1.76789 | 1.81236 | 1.75105 | 1.79837 | 1.81808 | 1.81397 |
| Joint, 21.86M | 1.76947 | 1.78255 | 1.78147 | 1.90188 | 1.77799 | 1.80365 | 1.91984 | 1.86010 |
| Joint, 95.94M | 1.75794 | 1.79389 | 1.76362 | 1.80186 | 1.75903 | 1.76396 | 1.87028 | 1.85746 |
| Crossed, 21.86M | 1.92029 | 1.90974 | 1.89689 | 1.99407 | 1.97073 | 2.03841 | 2.07102 | 1.91224 |

**Rate search.** The rule ranked first of 20. Its mean paired difference against direct Qwen was −0.06412, with a descriptive 95% book bootstrap interval of [−0.09716, −0.03348]. Most of that came from the 60k training size (−0.12753 vs −0.00071 at 180k). Against the original grid it won two books, tied two and lost two, averaging −0.00500 [−0.01790, +0.00427]. GP-EI chose the same recipe as the rule 19 of 24 times. It found more full validation winners (23 vs 20). The rule's fresh-test lead over GP-EI was small (difference −0.00089 [−0.00287, +0.00048]) and shrank to 0.00002 without one 180k search on *Little Women*. Always choosing two low rates scored 1.73898. These controls leave little evidence that a learned ranker is needed on this menu.

**Scale.** Matching two books, both sizes and the first seed pair across the joint menus, test loss rose from 1.74365 to 1.75392 to 1.75794 for the rule and from 1.75374 to 1.76340 to 1.79389 for the hybrid. On the full 21.86M and 95.94M comparisons the rule beat Qwen direct by 0.01199 and 0.00567. Omit its largest gain per tier (first 60k searches on *Dracula* and *Little Women*, respectively) and Qwen leads by 0.00194 and 0.00242. All observations remain in the table. At 95.94M, protecting a low rate and letting Qwen choose after the hybrid's first cut tied at 1.75642 in exploratory comparisons on just four searches.

**Where the forecast fails.** In the rate-only study, 66 of 72 panels kept their full validation winner in the hybrid's first two picks. Only 43 finished that winner. The rule finished 65 and Qwen ranking finished 10. In the 36 high-reuse panels the hybrid's first cut was perfect. An [exploratory replay](posthoc-validation.csv) finishing the lower-rate survivor raised wins from 23 to 27 but increased mean excess validation loss from 0.055 to 0.090. We would next train the 60% decision to minimize the expected loss of dropping a candidate and test on a fresh menu with an elapsed-time budget. The replay has no fresh test endpoint.

**Search space matters.** On the two nonfiction works direct Qwen beat both the hybrid and rule on each book average. In the fixed bundles at 180k the highest rate won 10 of 12 validation panels. The rule never tried it. The hybrid retained two winners, Qwen ranking retained 12, and ten of those finished. On the 180k novel rate panels the highest rate won only seven of 36. See [all 720 examples](examples.csv). Both data and menus changed. This does not isolate a genre effect.

## What the comparison measures

The [main study](../../docs/scale-search.md) froze the six-fit rule, hybrid, controls, corpora, search seeds, deployment seeds and budget before the new training runs. It compares 20 strategies in 52 contexts. The [additional study](../../docs/factor-search.md) was specified during the first collection, before test outcomes. It compares 21 strategies in eight more contexts. A context fixes the book, training size, model, menu and seed pair.

| Menu | Parameters | Works | Seeds per size | Configurations per context | Search runs |
|---|---:|---:|---:|---:|---:|
| Rates | 1,825,280 | 6 | 2 | 12 | 288 |
| Joint, small | 1,825,280 | 4 | 1 | 12 | 96 |
| Joint, medium | 21,863,168 | 4 | 2 | 12 | 192 |
| Joint, wide | 95,944,448 | 2 | 1 | 12 | 48 |
| Fully crossed | 21,863,168 | 2 | 2 | 32 | 256 |

The six novels in order are *Dracula*, *Little Women*, *Vanity Fair*, *The Woman in White*, *Uncle Tom’s Cabin* and *North and South*. Smaller panels use the first four or first two works. The crossed comparison uses *Life on the Mississippi* and *South*. Each text contributes nested prefixes of 60,000 and 180,000 bytes, with disjoint validation and test regions fixed across the two sizes. The [novel](../../catalog/scale-text-20261229/sources.json) and [nonfiction](../../catalog/factor-text-20261229/sources.json) catalogs give the editions, hashes and overlap checks. Freshness refers to this project's evaluation history. Qwen may have seen these works in pretraining.

Each fit trains a two-block byte mixer on 3,276,800 sampled targets. Context length is 64. Batches of 8 or 16 mean 6,400 or 3,200 updates. Each strategy spends six full-fit equivalents in search. All select the lowest final validation loss among completed candidates. Each study seals the choices across all its contexts before retraining distinct choices with a new seed and scoring test text. Shared choices receive the identical test measurement. The tables average over sizes and seed pairs within work, then across works. Negative paired differences favor the first method. Book bootstrap ranges use 20,000 paired resamples and are descriptive. No correction for selecting the best among many methods is implied.

### Where the forecasts enter

* The six-fit rule finishes two rates from each of three groups. Above or at 32 targets per training byte it takes the lowest pair. Otherwise it takes the middle pair. The two observed exposures are 54.6 and 18.2, so these data cannot estimate an optimal threshold. The always-low control changes only the second case.
* The frozen hybrid averages local retrieval and split forecast ranks at 20%. It promotes two of four to 60%, then finishes the one with lower current validation loss. This new schedule spends 0.8 + 0.8 + 0.4 fits per group. A 512-target step equivalent preserves the historical exposure feature. The rankers have no explicit input for the optimizer or batch size. [Panel diagnostics](gates.json) and [panel rows](panels.csv) use complete validation curves retrospectively to see which gate dropped a winner. These comparisons use common groups only.
* Qwen3-32B ranks the same prefixes under four balanced letter orderings. Qwen direct selects six sequential full runs in the novel study. In the crossed study it chooses two rates up front per bundle. There, Qwen proposes three bundles for all adaptive variants. Fixed variants use the same three predetermined bundles. Model decisions use constrained single-letter outputs with thinking disabled. The result does not cover arbitrary reasoning or code-writing agents.
* The original grid takes the first six configurations from an ordered menu. The balanced grid spreads choices across groups or binary factors. GP expected improvement starts with a seeded space-filling triple. Successive halving uses 12, 6 and 3 candidates at 25%, 50% and 100%. Our finite Hyperband comparison uses three two-fit brackets. On the crossed menu these two methods start from a seeded subset of 12. [Allocation code](../../scripts/scale_controls.py) specifies the exact variants.

### Compute accounting

A policy can read only its purchased observations from the shared bank. Each is charged the cumulative time to the last observation it used for each run, plus selection time and model latency, even when another strategy bought the same work. The final fresh fit and test are also charged. Estimated warm USD equals the total single-device seconds times 4.39 / 7,200. Cold model loading, archive operations and hypothetical checkpoint resume overhead are excluded. The physical benchmark trains full curves for audit. Its duration and cost are separate from these replay estimates.

Search and deployment had common time ceilings within model size. We check them after replay. Search ceilings were 360, 1,200 and 3,600 seconds at increasing widths. Deployment had a separate allowance of one quarter as much. The experiment matches training targets exactly. Batch mix, probes, optimizer updates, inference and measured seconds can differ. In the joint novel panels the main rule, hybrid and Qwen ranking also share the same aggregate optimizer and batch allocation, totaling 25,600 updates per search.

The 1,208 policy decisions all stayed under both ceilings. Each used 19,660,800 search targets plus 3,276,800 in fresh training. Estimated warm costs include final training and test. On the rate menu the rule used zero model tokens and cost $0.03160 per decision. Direct Qwen used 2,815 tokens and cost $0.03225. Ranking used 7,191 and cost $0.03383. GP-EI cost $0.03159 with zero tokens.

| Crossed search | Mean Qwen tokens | Warm USD | Test loss |
|---|---:|---:|---:|
| Qwen proposals + rule | 1,270 | 0.05574 | 1.92029 |
| Qwen proposals + hybrid | 1,486 | 0.05890 | 1.90974 |
| Qwen direct | 3,383 | 0.05714 | 1.89689 |
| Qwen ranking | 8,740 | 0.05925 | 1.99407 |
| Hybrid then Qwen | 5,361 | 0.05939 | 1.89983 |

Against direct Qwen the hybrid saved 56.1% of tokens yet cost 3.1% more and increased test loss by 0.01285. Against Qwen ranking it saved 83.0% of tokens and 0.6% of cost, reducing loss by 0.08433. It won only three of eight searches and tied one. A single 0.53305 improvement on *Life on the Mississippi* accounted for 79% of the total advantage over ranking. Charging fewer model tokens is a weak proxy for the cost of training the proposed models.

### Hardware and provenance

On two NVIDIA A100-SXM4-80GB GPUs, 880 search candidates and 305 distinct fresh fits completed with no failed training attempts, for 3,883,008,000 training targets. The two queues made 1,904 distinct Qwen calls totaling 1,110,837 input and output tokens, excluding warmups. The first candidate started at 07:01:24 UTC on 29 December 2026. The final test ended at 09:08:54 UTC. The elapsed 127.5 minutes including the gap between queues would cost about $9.33 at the displayed rate. This excludes initial setup, subsequent archiving and idle time. It is an estimate of the experiment window. The [timing file](timing.json) lists the two windows separately. Both GPUs recorded a median 94% utilization in each study at the sampling interval of 10 seconds. Means were 84.5% and 86.8% on the novels, 84.6% and 81.2% on nonfiction.

Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4 and Transformers 4.57.3. Training used BF16 autocast with FP32 master weights and evaluation. The two queues used Qwen/Qwen3-32B revision `9216db5781bf21249d130ec9da846c4624c16137`. Across both GPUs 34 preflight profiles checked deterministic restoration and sibling isolation before collection.

| Study | Frozen source | SHA-256 of freeze.json |
|---|---|---|
| Novels | [09d69bc](https://github.com/g4nesh/td-model/commit/09d69bc65288474182a7c15555e9bdf95f60ca45) | `bd834475ea8b7b96bed016fb22abede1de9500ef3a7ceaa3be03e1a4f16ec481` |
| Nonfiction | [ac7ce43](https://github.com/g4nesh/td-model/commit/ac7ce43437da980c4b6d6cb65db1cf3cea2f6a01) | `c8c7fc8a5a7ff9ae5463e3eefbe6f40b213c1547c180954c013475299c262f8c` |

## Design decisions and alternatives

| Decision | Alternative considered | Why |
|---|---|---|
| Keep a rate-only replication alongside wider joint searches | Change all dimensions at once | The replication tests the earlier rule on fresh books. The joint search tests its limits. |
| Pair widths on the same two works, sizes and first seed | Pool all widths and datasets | The matched set avoids confusing book difficulty with width. The wider tier has few independent units. |
| Keep fit length fixed as width grows | Scale targets with parameters | Preserves exposure and tests transfer under a short budget. The largest model saw 0.034 targets per parameter. It cannot establish a general scaling law. |
| Add a crossed nonfiction menu with adaptive proposals | Rely solely on the three rotating bundles | The latter couple batch, decay and optimizer. The extra study lets Qwen choose which regions to try. Adam and AdamW apply decay differently. |
| Match targets and report actual times and tokens | Treat a fit or one Qwen call as a fixed dollar amount | Policy overhead and batch speed differ. A strict time-to-quality race remains a separate experiment. |
| Train full trajectories once, replay restricted prefixes, then retrain distinct winners | Train each policy independently from scratch | Shares measurement noise and permits validation diagnostics. Pause and resume costs remain unmeasured. |
| Save every curve, state digest, prompt and timing, plus one full terminal checkpoint per cohort | Store every optimizer state | The pod had limited disk. These are unbranched trajectories. Only the five serialized states can be restored directly. |
| Use book-level comparisons, with seeds paired | Count every decision as independent | Multiple decisions share data, initializations, curves and sometimes the same final result. |
| Keep the paper tables editable and put all methods in an offline explorer | Include all 101 rows in the main paper | Readers can inspect the full comparison and change the reference without losing the main question. |

## Reproduction

The [private snapshot](../../catalog/artifact_snapshots/scale-search-2026-12-29.json) preserves both frozen manifests, history, Qwen weight receipt, corpora, prompts, probabilities, receipts, telemetry, logs and five checkpoints. It excludes the separate pretrained Qwen weights. See the [publication receipt](../../catalog/artifact_snapshots/scale-search-2026-12-29.published.json).

A [clean restore](verification.json) verified 4,475 files against the manifest. The original pod files and compressed local snapshot remain intact. The Mac's loose copies of the five terminal checkpoints were removed after hash verification. Restore before using raw checks. Compact checks, the paper and the offline explorer work without those files.

The raw replay reproduced all 1,208 decisions. The panel checks covered 156 novel and 24 nonfiction groups. The paper checks reproduced 28 table rows, six book contrasts and the sensitivity calculations. The two source JSON checks and structural protocol validation passed. Local pytest reported 1,221 passed and 96 skipped with a logical-core fallback warning. Unittest ran 366 tests with 18 skips. The two suites overlap. GPU preflight checks ran separately on the pod.

Check the published decision ledger and paper from the repository root with the project environment. These commands need no GPU.

```sh
.venv/bin/python -m scripts.scale_report
.venv/bin/python -m scripts.scale_paper
.venv/bin/python -m scripts.scale_examples
.venv/bin/python -m scripts.scale_explorer
```

For an independent replay of allocation and scoring, restore the archived files into a clean checkout first. The following checks replay numerical decisions and verify cached Qwen answers. They do not run inference again.

```sh
.venv/bin/python scripts/experiment_archive.py restore --tag scale-search-2026-12-29
.venv/bin/python -m scripts.scale_report --raw
.venv/bin/python -m scripts.scale_gates
.venv/bin/python -m scripts.scale_examples --raw
.venv/bin/python -m scripts.scale_posthoc
```
