# What does it cost to drop a finalist at 60%?

[Interactive comparison](explorer.html) · [Paper, §12](../../paper/search-elimination-2026-12-29.pdf) · [Predictor](predictor.json) · [Frozen design](../../docs/regret-search.md) · [Private experiment archive](https://github.com/g4nesh/td-model/releases/tag/regret-search-2026-12-29)

[Follow-up replay and live pilot design](shortlist.md) asks whether a three-run shortlist can recover the six-fit result. The [live follow-up on 12 new works](../shortlist-2026-12-30/README.md) tested the shortlist against both six-fit baselines.

**Use the predictor if you already have two partially trained candidates and can finish only one.** In the rate search it corrected 44 decisions the frozen hybrid got wrong and introduced two mistakes. Starting a new search on this menu, I would use the six-fit rule. It chose the same recipe as the predictor in 32 of 36 searches and had slightly lower mean test loss and estimated cost. The study gives little evidence for replacing Bayesian search.

## What the forecasts got right

Dropping candidate A costs max(0, final validation loss of B − final validation loss of A). The predictor estimates both costs in nats per byte. It keeps the more costly candidate to lose. This score measures the cost of a wrong choice within a pair. Another group can still supply the best model in the whole search.

At 20% the original 50/50 retrieval and split hybrid chooses two of four rates in each of three groups. At 60% it finishes the one with lower current validation loss. We kept its two finalists fixed and replaced only that last decision. We also measured **fresh-seed test loss** from retraining the lowest final validation choice across groups.

| Cohort | Better finalist kept, hybrid → predictor | Mean loss from discarding the better one, including zero-cost decisions | Correct group winners still available at 60% | Final recipe changed |
|---|---:|---:|---:|---:|
| 1.83M rate search | 59 → 101 of 108 | 0.03151 → 0.00077 | 99 of 108 | 21 of 36 |
| 21.86M changed menu | 23 → 36 of 36 | 0.03770 → 0.00000 | 24 of 36 | 4 of 12 |

The rate study's mean penalty fell **97.6%**. That percentage applies only to the penalty for choosing the wrong finalist. Fresh test loss improved by 0.01288 nats per byte versus the hybrid. At 105k training bytes, just below the reuse threshold, correct calls rose from 9 to 32 of 36. At 180k, 33 correct calls versus 25 translated to almost identical test losses (1.56449 versus 1.56458).

**One reversal.** On *The History of the Peloponnesian War* with 105k training bytes, seed 950006, rate 0.00180 had lower validation loss at 60% (1.593 vs 1.621). The predictor estimated a cost of 0.01654 for dropping 0.00088 and 0.00516 for dropping 0.00180. It kept 0.00088. Final validation favored it by 0.03770. The two fresh test losses were 1.64462 and 1.69971. This illustrates directionally useful scores with imperfect magnitudes. [Input through 60%](example.json)

## Equal training budgets

Mean test loss is in nats per byte, lower is better. Warm USD includes the fresh fit and test. Each column averages within a work first, then equally across six works. The two cohorts share those works.

| Policy | 1.83M test | USD | Qwen tokens | 21.86M test | USD | Qwen tokens |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid + elimination predictor, primary | 1.67049 | 0.03232 | 0 | 1.69723 | 0.04697 | 0 |
| Hybrid + plan only at 60% | 1.66986 | 0.03232 | 0 | 1.69723 | 0.04697 | 0 |
| Reuse pair + predictor | 1.66986 | 0.03230 | 0 | 1.69417 | 0.04695 | 0 |
| Six-fit reuse rule | 1.66996 | 0.03165 | 0 | 1.69417 | 0.04568 | 0 |
| Bayesian optimization, GP-EI | 1.67069 | 0.03165 | 0 | 1.69623 | 0.04569 | 0 |
| Fixed grid | 1.67191 | 0.03164 | 0 | 1.70370 | 0.04566 | 0 |
| Original hybrid | 1.68337 | 0.03230 | 0 | 1.71046 | 0.04697 | 0 |
| Direct Qwen3-32B | 1.73256 | 0.03224 | 2,816 | 1.69505 | 0.04631 | 2,869 |
| Qwen ranking | 1.79234 | 0.03387 | 7,185 | 1.76368 | 0.04855 | 7,221 |
| Qwen ranking + predictor | 1.78987 | 0.03387 | 7,185 | 1.76176 | 0.04855 | 7,221 |

[All 33 policies by size](methods.csv) · [1,584 decisions](decisions.csv) · [3,456 pair decisions](gates.csv) · [Paired comparisons](contrasts.json) · [Exploratory checks](sensitivity.json)

### How strong is the result?

* With the same finalists, the primary reduced test loss on five of six book averages in rate search. The difference was −0.01288 with a descriptive 95% book bootstrap interval of [−0.02069, −0.00490]. On the changed menu the difference was −0.01323 [−0.03001, +0.00061], three wins, two ties and one loss.
* The primary beat direct Qwen on all six rate-search book averages, by 0.06208 on average. Much of that gap came from 60k bytes (1.78293 vs 1.96392). At 180k direct Qwen slightly led (1.56340 vs 1.56449). Direct Qwen also beat the primary by 0.00218 on the changed menu. On the rate menu Qwen ranking kept only 26 of 108 group winners at the first cut. Correcting later choices could recover few of those losses.
* Versus GP-EI the primary differed by −0.00020 [−0.00284, +0.00194] and +0.00099 [−0.00866, +0.00726]. Versus the six-fit rule it differed by +0.00053 [−0.00024, +0.00150] and +0.00306 [0.00000, +0.00627]. There is no reliable advantage here.
* The strongest exploratory combination used the reuse rule to choose two candidates per group and the new predictor to finish one. It matched the six-fit rule's choices in **47 of 48** searches and cost about 2–3% more. The one different choice slightly helped in rate search. With the hybrid first cut, a predictor using only recipe features at 60% matched the primary's final choices 45 of 48 times. It still used curves at 20%. More accurate pair decisions have limited value when the other groups already contain the best choice.
* The same six works supply all repeated measures. The intervals resample whole works 20,000 times, with no adjustment for comparing many variants. The larger cohort used one fresh seed per context. It changed the rate menu, model, batch, decay and optimizer options together. We cannot attribute a difference to scale alone. These small byte models do not establish transfer to long pretraining or an unrestricted research agent.

**Next experiment.** On the larger menu the second cut left zero validation regret among survivors. All 0.00500 mean excess search validation loss was already determined at 20%. Freeze the second cut. At 20%, compare the ordinary top two against keeping the leader and the candidate with the highest predicted chance of improving on that leader, accounting for correlated errors. Include the rule and GP-EI. Use new tasks, multiple fresh seeds and a hard elapsed-time cap with actual pause and resume costs. Require a gain in final test loss at that cap.

## Methods and design choices

| Decision | Choice and alternatives considered |
|---|---|
| Forecast target | One-sided loss from dropping each finalist. A binary win label ignores severity. The existing hybrid ranks by current validation. We measured both decision accuracy and cost. |
| Freeze | The primary blends kernel regression on remaining loss change (50%), paired ridge on residual differences (25%) and nearest-pair costs (25%). We also tested each component, direct cost ridge, shrinkage, static recipe features, majority vote, a 0.01 margin fallback, slope extrapolation and always finishing the lower rate. Other first cuts used Qwen or reuse. |
| Inputs | Training and validation losses at 5% increments through 60%, recipe, reuse, slope and gap features. Forecasts use no future observations. The static second cut tests how much the dynamics add. Scores estimate risk without a calibration guarantee. |
| Historical data | 880 records from eight prior works give 1,320 correlated pairs in 220 groups. Eight groups repeat exactly at fitting precision, leaving 848 distinct records. A separate refit on 212 groups changed zero of 144 finalist choices. The primary forecast's mean absolute error across both costs was 0.00967 and 0.01524, versus 0.06104 and 0.06528 using the 60% loss difference. |
| Search | The six-fit rule finishes the lowest two rates in each group at 32 or more sampled targets per training byte, otherwise the middle two. GP-EI uses three space-filling trials and three sequential acquisitions. Direct Qwen selects six runs sequentially. Ranking uses four balanced orders at 20% and current loss at 60%. Qwen used constrained one-letter decisions with thinking off. |
| Datasets | Three novels and three nonfiction works, all new to this evaluation. *Mansfield Park* shares an author with an earlier book. No exact 128-byte match crossed the 18 new splits or connected them to 123 older splits. Shorter overlap and Qwen pretraining exposure remain possible. [Catalog, exclusions and hashes](../../catalog/regret-text-20261229/sources.json) |
| Allocation | Collect complete trajectories once to measure the cost of every discarded finalist. Replay each policy with only the observations it bought, then lock all choices and retrain every distinct choice on a fresh seed. This permits paired comparisons. A live stopping trial would measure realized compute savings. |
| Storage | Keep the trained predictor, curves, Qwen prompts and responses, deployment results, telemetry, state hashes and one full deployment checkpoint. Keep the Qwen revision and digests so the base model can be recovered without copying its weights. |

### Compute and provenance

The rate study used three nested sizes (60k, 105k and 180k bytes), two seed pairs, 1,825,280 parameters, batch eight and 6,400 steps per fit. The stress test used 60k and 180k, one seed pair, 21,863,168 parameters, batch 16 and 3,200 steps. All 12 rates in the first menu appeared in training history. The second menu used 12 new rates. Both use two-block causal byte mixers at context 64. The same held-out regions are used across sizes within a work.

Every policy bought 19,660,800 search targets and 38,400 or 19,200 updates, followed by 3,276,800 fresh targets. Screening spends three groups × (4 × 0.2 + 2 × 0.4 + 1 × 0.4) = six fit equivalents. Warm time ceilings were 360 or 1,200 seconds for search and 90 or 300 for retraining and test. Zero overruns occurred. Total seconds and FLOPs including inference can differ. Warm USD equals (purchased prefix seconds + numerical selection + Qwen latency + fresh fit and test seconds) × 4.39 / 7,200. Shared choices and calls incur full charges in each replay. This excludes cold starts, historical fitting, archival work and hypothetical resumption costs. The predictor used zero Qwen tokens yet cost 0.25% and 1.42% more than direct Qwen. Its extra partial runs each incur setup and evaluation work.

[Timing and hashes](timing.json) record 576 search fits, 238 fresh fits, 2,667,315,200 training targets, 1,428 distinct Qwen calls and 843,812 prompt plus output tokens. All attempts completed. The two A100-SXM4-80GB devices averaged 80.2% and 82.5% utilization over 380 ten-second samples each, median 87% on both. Eight deterministic preflight checks passed. Runtime used Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, BF16 forward passes, NumPy 2.5.4 and Transformers 4.57.3. Qwen3-32B revision was `9216db5781bf21249d130ec9da846c4624c16137`.

The physical run from first search fit to last deployment took 62.2 minutes, about $4.55 at $4.39 per pod hour. The queue verified at 20:50 UTC on 29 December 2026. The pod remained allocated through a monitoring interruption and backup checks until approximately 21:20 UTC. Allow about $2.21 more after verification. These are estimates, excluding earlier setup and unrelated work. RunPod showed $0.00/hr after stopping.

## Use and reproduce

From the project root, the standalone scorer accepts [two matched prefixes](example.json) in ascending or descending rate order. Supply 13 measurements per loss series from 0% to 60%. Output indexes start at zero. The candidate with the larger predicted cost of elimination is kept. The example keeps 0.00088. The following checks require no local language model or GPU.

```sh
.venv/bin/python -m scripts.regret_predict reports/regret-2026-12-29/example.json
.venv/bin/python -m scripts.regret_analysis
.venv/bin/python -m scripts.regret_explorer
.venv/bin/python -m scripts.regret_paper
```

Collection used [commit 2f4a084](https://github.com/g4nesh/td-model/commit/2f4a0842fbb6561f627a18cd1140dace88a09811) and [this protocol](../../docs/regret-search.md). The compact private snapshot contains 3,180 files, including the historical hybrid inputs and the Qwen file manifest. Restore it only if the local run is missing. The raw audit replays the decisions without loading the language model. The optional sensitivity refit also requires the historical scale-search training bank.

```sh
.venv/bin/python scripts/experiment_archive.py restore --tag regret-search-2026-12-29
.venv/bin/python -m scripts.regret_transport verify
.venv/bin/python -m scripts.regret_report
.venv/bin/python -m scripts.regret_sensitivity
```

The local audit replayed all choices and checked 3,456 gate decisions. Independent checks matched the observation hashes, fresh test numerators and denominators and budgets. The portable scorer reproduced all 144 primary decisions. The test suite reported 1,241 passed and 96 skipped under pytest, plus 394 passing subtests and one joblib core-count warning. Unittest discovery ran 383 tests with 18 skips. The protocol and two historical source JSON checks passed. The catalog records the [snapshot](../../catalog/artifact_snapshots/regret-search-2026-12-29.json) and [verified release](../../catalog/artifact_snapshots/regret-search-2026-12-29.published.json).
