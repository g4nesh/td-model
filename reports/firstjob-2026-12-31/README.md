# When should a research agent reuse an optimizer recipe?

**31 December 2026 · 71.25M parameters · Two A100s · 144 searches · 370 fits**

**The pilot cleared the 50% target in the main campaign. The known default was a better choice.** Tuning once and reusing the winning recipe saved 54.14% of active GPU time and 54.46% of training targets against the fixed pair. It saved 83.50% of time against six, matching the final weights and test loss on all 24 books. Starting with the prior default, AdamW at 0.00075 and decay 0.075, matched the same 24 models and cost 178 fewer GPU-seconds. Under heavier reuse, the pilot chose a worse recipe for 11 of 12 books.

[Paper](../../paper/firstjob.pdf) · [LaTeX](../../paper/firstjob.tex) · [Overleaf](../../paper/firstjob.zip) · [Interactive results](explorer.html) · [144 choices](firstjob-searches.csv) · [Full results](firstjob.json) · [Independent reconstruction](independent.json) · [Design decisions and alternatives](decisions.md)

## A prospective test

The [previous replay](../matched-2026-12-30/README.md) suggested replacing two dedicated calibration books with one required job. We [locked the rule](freeze.json) and [pushed the implementation](https://github.com/g4nesh/td-model/commit/01fc40498cee866439a205512e3e62c7a885ce9e) before launching. Run all six recipes on the first book, deliver that winner and transfer only its optimizer, rate and decay. Every later job trains a single fresh model and chooses its own checkpoint. The pilot picks by validation before scoring the first test split.

Each policy actually ran on the same job seed, text and GPU. No policy used any training done by another. All arms allowed raw checkpoints, two-checkpoint means and three-checkpoint means. The fixed pair used the extreme rates 0.0002 and 0.0031. It omitted both pilot choices. The diagnostic default came from the previous study and had no access to this panel when defined.

**Frozen criterion** · For each of the fixed pair and six-recipe controls, require at most half the total active seconds, at most half the training targets, and no increase in mean final test loss. Each job contributes equally. This is an empirical threshold for the observed campaign. Twenty-four books sharing one pilot do not give 24 independent calibration replications.

## Main campaign

The 24 jobs each used 180,000 training bytes. Loss is held-out cross-entropy in nats per byte, lower is better. Time, training and costs are totals. M denotes millions of next-byte predictions.

| Policy | Fits | GPU seconds | Training M | Train + eval M | Active cost | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Six with averaging | 144 | 4,767.3 | 422.71 | 546.54 | $2.91 | 1.611960 |
| Fixed pair | 48 | 1,715.7 | 150.73 | 196.12 | $1.05 | 1.647878 |
| **Pilot then reuse** | 29 | 786.8 | 68.65 | 90.03 | $0.48 | **1.611960** |
| **Known default** | 24 | **608.9** | **52.76** | **69.54** | **$0.37** | **1.611960** |

* The first book, *Villa Rubein, and Other Stories*, selected the known default. Six independently selected that same recipe and the same three-checkpoint average as the pilot on every book.
* Against the pair, the pilot recovered its initial expense by job 5 and met both half-cost thresholds with no mean test penalty by job 19. The savings including evaluation targets were 54.09%. Mean test loss fell by 0.035918. It improved on 23 books and worsened by 0.027690 on *Meditations*. Equal or better mean quality does not guarantee every deployment improves.
* Against six, the pilot reached the joint threshold by job 3. Training targets fell by 83.76%. The default alone saved 64.51% of time against the pair and 87.23% against six. Calibration added 29.22% to the default's time for identical final weights.

## Higher reuse

All 12 stress jobs ran, each with 60,000 training bytes, a fresh seed and a separate campaign-level calibration. The books also appear in main. The first book, seeds and campaign length changed along with the data budget. These observations cannot isolate the causal effect of data reuse.

| Policy | Fits | GPU seconds | Training M | Train + eval M | Active cost | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Six with averaging | 72 | 1,463.1 | 128.45 | 165.50 | $0.89 | 1.793754 |
| Fixed pair | 24 | 555.7 | 48.33 | 62.92 | $0.34 | 1.811130 |
| Pilot then reuse | 17 | 421.9 | 35.06 | 45.90 | $0.26 | 1.806364 |
| **Known default** | 12 | **168.0** | **13.27** | **17.73** | **$0.10** | **1.790007** |

On *Wild Flowers*, AdamW at 0.00175 with decay 0.2 edged out the default on validation (1.82814 vs 1.83211), then lost on test (2.01281 vs 1.99304). The policy carried that first decision into every later job. Six selected 0.00075 six times, 0.00175 three times, 0.00055 twice and 0.0002 once.

The pilot saved just 24.07% of time and 27.46% of training targets versus the pair. Against six it saved 71.16% of time but lost on nine books and tied three, raising mean test loss by 0.012610. The default cost less and beat the pilot by 0.016357 on average. Against six the default won five, tied six and lost one, yielding an average advantage of 0.003747. Choosing the best validation checkpoint out of a wider set can still hurt held-out test performance.

## Which experiment should an agent run?

For this exact configuration, keep the known default. The useful next prediction is **whether an extra experiment is worth buying**. Freeze a default before seeing a new configuration. Use early probes of a challenger only if their expected reduction in test loss justifies their cost. Evaluate against a free choice of default plus its full training cost, charge probes and any restarts, and hold out entire model configurations. One reasonable decision rule would compare expected loss improvement to a predeclared value per GPU-second times incremental seconds. That rule remains a proposal.

Two retrospective checks highlight the risk of premature switching.

* [Alternative starts and eight pilot cutoffs](pilot-sensitivity.json) used six-fit validation traces. At full patience with averaging, every possible first book gave the same 24 main winners. Raw ranking agreed for only 6 of the 24 possible first books. At 10% of the schedule, every main and stress book chose the known default. Training all six to 10% on the first book and continuing only the selected recipe projects 63.91% fewer training targets than the pair on main. There is no live time estimate for that shortcut.
* [Cross-architecture check](historical-check.json) asked whether each job's early choice matched its own eventual six-recipe winner. On the earlier two-seed panel, the 10% ranking was correct on 48/48 GELU jobs and 0/48 SwiGLU jobs. By 60% it was correct on all 96. The new main and stress panels had 24/24 and 6/12 correct at 10%, then 24/24 and 11/12 at 60%. This analysis used validation only. The comparisons share traces and are exploratory.

These results support cutting the cost of repeated optimizer searches on a narrow workload. They do not establish a universal predictor, a 50% speedup for a single training run or an advantage over a frontier agent. No LLM ran in this test.

## Verification and accounting

* The [24 new works](../../catalog/firstjob-text-20261231/sources.json) are evenly split between fiction and nonfiction, each by a different author. All 72 splits passed an exact 128-byte overlap screen against each other and 441 historical splits. The [plan](../../docs/firstjob.md) specifies the 10-block width-768 Transformer, rate/decay menu, 80-step probes, two-miss patience, maximum 1,600 steps, 32 sequences and 64 targets per sequence.
* Active policy time includes routing, data loading, setup, fitting, discarded candidates, averaging, validation, selection, hashing, synchronized test scoring and closure. The chosen model goes directly to test. Timers exclude common infrastructure and idle waits. Both campaigns together used 919,961,600 training targets and 274,311,424 evaluation targets. Evaluation includes both sides of every probe, the selected checkpoint recheck and final test windows.
* All arms shared a 5,569.389-second monitored window including profiling and audit, about **$6.79** at $4.39/hour for two A100 SXM 80 GB GPUs. Active costs above allocate half the pod price per busy GPU-hour, totaling $6.39 before rounding. Neither estimate includes initial workspace setup, transfer or unmonitored idle time. Each device had 373 samples. Utilization averaged 92.02% and 85.90%. The second worker finished its main jobs earlier and waited at the campaign boundary. Subsequent paired admissions also created waits.
* Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4, BF16 forward, fused optimizers. All 12 staged tests passed. Both Adam and AdamW passed exact unchanged restoration, sibling isolation and state checks on both GPUs. No failed attempts or missing scores. All four methods have matched curve checks. The independent reconstruction verifies accounting and choices using measured scores and hashes, without refitting.
* Both source JSON checks and the structural protocol validator passed. On the Mac, pytest reported 1,413 passed and 106 skipped with one CPU-count warning. Unittest ran 529 with 28 skipped. These suites overlap.
* [616 files](../../catalog/artifact_snapshots/firstjob-search-2026-12-31.files.json) restored and verified on the Mac. [Private release](https://github.com/g4nesh/td-model/releases/tag/firstjob-search-2026-12-31) · [Release verification](../../catalog/artifact_snapshots/firstjob-search-2026-12-31.published.json). The engine retained candidate weights in memory for scoring. The archive holds inputs, curves, hashes, selectors, timings and logs. There are no per-trial weight binaries.

### Reproduce from the private snapshot

```sh
.venv/bin/python -B -m scripts.firstjob_transport verify
.venv/bin/python -B -m scripts.firstjob_report --pod-usd-per-hour 4.39
.venv/bin/python -B -m scripts.check_firstjob
.venv/bin/python -B -m scripts.firstjob_replay
.venv/bin/python -B -m scripts.firstjob_explorer
# Also restore matched-search-2026-12-30 for the cross-architecture check.
.venv/bin/python -B -m scripts.firstjob_history
```
