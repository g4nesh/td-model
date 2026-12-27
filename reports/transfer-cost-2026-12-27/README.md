# Forecasting the last 80% and deciding what to finish

**The frozen 50/50 hybrid missed all four winners.** It brought the average error on the remaining curve down 12.1% versus the prefix power law. Its final loss forecasts were too optimistic on 22/24 runs. The top-two uncertainty rule reduced measured training GPU time by 51.0% and left the selected models 2.35% above the best validation perplexity on average. A simpler rule explained the best three-candidate result. Keep all three cosine schedules.

[Interactive explorer](replay.html) · [Study design](protocol.md) · [Forecasts](issued.json) · [Sealed decisions](gate.json) · [Scoring](comparison.json) · [Audit](audit.json) · [Private artifacts](https://github.com/g4nesh/td-model/releases/tag/transfer-cost-2026-12-27)

## How to read this result

The earlier [WikiText-2 study](../sim-transfer-2026-12-27/README.md) suggested averaging two predictors after seeing those outcomes. We verified exact agreement at all 384 historical forecast points, then locked the average before collecting any new training curves. One component aligns an earlier learning curve to the observed prefix. The other extrapolates recent learning speed using the remaining area under the learning-rate schedule. Their arithmetic mean forecasts validation negative log likelihood (NLL) in nats per byte.

The primary experiment used two fresh model designs, two fresh text sources and longer budgets. The causal MLP mixer has 5,084,224 parameters and the gated exponential-trace state-space model has 5,077,248. Both are three-layer byte language models. Budgets rose from the prior maximum of 12,800 updates to 16,000 and 19,200. None of these experiments measures frontier-model scale, token-level KL divergence or the recovery of model weights.

Each group shared initialization, data order and a seed across three learning rates and two schedules. The 12 matched flat/cosine pairs reproduced loss and telemetry exactly through warmup. The primary validation sample contains 2,048 fixed byte targets. A second check scores 111,488 Shakespeare targets or 75,200 prose targets per model, after exact replay of the primary metric. The separate test split remained reserved.

| Group | Text / model / steps | Live pair | Primary winner | Live loss penalty | Larger validation winner |
|---|---|---|---|---:|---|
| A | Shakespeare · mixer · 16,000 | A1, A2 | A4 · 1.5357 | 0.0283 | A4 |
| B | Pride and Prejudice · mixer · 19,200 | B5, B6 | B4 · 1.2121 | 0.0056 | B4 |
| C | Pride and Prejudice · state space · 16,000 | C2, C1 | C4 · 1.1680 | 0.0500 | C4 |
| D | Shakespeare · state space · 19,200 | D6, D1 | D5 · 1.4849 | 0.0083 | D6 |

The live pair kept the dense winner in D but deployed D1 using the primary metric. Re-evaluating the original choices on the larger sample gave a mean 1.87% perplexity penalty for live search and 0.45% even for exhaustive search. Selecting the minimum of six noisy measurements can cost accuracy. No decision used dense outcomes.

## 1 · Numerical forecasting

Five validation observations through 20%, the budget, peak learning rate and schedule determine the entire forecast at 25%, 30%, …, 100%. All 16 future points have equal weight. Endpoint error and future-curve error are mean absolute errors. Endpoint hits count forecasts within 5% relative byte perplexity. Qwen predicts only the endpoint in this study. Its full-pool entries average the same two shuffled orders for each of the 24 candidates.

| Forecast | Curve MAE | Final MAE | Final hits |
|---|---:|---:|---:|
| Frozen 50/50 | 0.07940 | 0.13198 | 2/24 |
| Adaptive alone | 0.08524 | 0.12777 | 5/24 |
| Speed × learning-rate area | 0.11159 | 0.16770 | 4/24 |
| Prefix power law | 0.09029 | 0.13250 | 4/24 |
| Current loss | 0.18492 | 0.23216 | 1/24 |
| Adaptive with historical schedule correction | 0.08027 | 0.11169 | 5/24 |
| Mean remaining change by schedule | 0.08939 | 0.12168 | 5/24 |
| Remaining-gain ridge with speed | 0.09736 | 0.13391 | 6/24 |
| Remaining-gain ridge without speed | **0.07931** | **0.08464** | 6/24 |
| Qwen3-14B, raw | — | 0.19914 | 3/24 |
| Qwen3-14B, hybrid hints | — | 0.13199 | 2/24 |

The two best curve averages differ by less than 0.0001. Only 1/24 hybrid runs kept every point within the 5% perplexity band, down from 16/24 on the earlier cohort used to choose the blend. The previous result overstated how well the model would carry over. Both components have negative average endpoint bias here, so averaging failed to cancel their errors. The ridge ablation is a better endpoint candidate for a new test. Its two-candidate screen still missed two winners. [Full forecasting diagnostics and matched slices](forecasts.json)

## 2 · Search decisions and costs

For each group, regret is the best completed NLL minus the minimum across all six. A retained winner has zero regret. Perplexity penalties average exp(regret) − 1 over the four groups. Charge the shared Qwen proposal to every method using the full candidate pool, and count the local inference GPU time once. Primary preferences were frozen before training.

**Score = 0.60 × regret / expected random-one regret + 0.30 × GPU seconds / exhaustive GPU seconds + 0.10 × LLM tokens / all-candidate Qwen tokens.**

Calculate each ratio within group, then average the four scores. Lower is better. Count training targets separately from LLM tokens. GPU cost uses the synchronized wall time of each training wave multiplied by two devices. Alternate policies use shares of these wave times allocated in proportion to worker time, with partial suffix charges for staged policies. Replays estimate the workload under the observed concurrency. Candidate-specific timing differences are noisy.

| Policy | Winners kept | PPL penalty | Training targets | Warm LLM tokens | GPU seconds | Score |
|---|---:|---:|---:|---:|---:|---:|
| Complete all six | 4/4 | 0% | 216.27M | 2,190 | 2,876 | **0.331** |
| Live uncertainty pair | 0/4 | 2.35% | 100.93M | 2,190 | 1,408 | 0.586 |
| Two lowest hybrid endpoints | 0/4 | 4.06% | 100.93M | 2,190 | 1,383 | 0.910 |
| Prefix power law, keep two | 2/4 | 1.62% | 100.93M | 2,190 | 1,355 | 0.532 |
| Schedule-adjusted adaptive, keep three | 3/4 | 0.50% | 129.76M | 2,190 | 1,743 | 0.365 |
| Staged current loss, six → three → one | 1/4 | 2.87% | 93.72M | 2,190 | 1,275 | 0.707 |
| Current loss, keep one | 1/4 | 3.04% | 72.09M | 2,190 | 986 | 0.707 |
| Qwen all → one | 1/4 | 3.04% | 72.09M | 7,100 | 1,005 | 0.778 |
| Hybrid screen → Qwen → one | 0/4 | 4.49% | 72.09M | 4,860 | 1,019 | 0.938 |
| Only the default | 0/4 | 3.08% | 36.04M | 0 | 488 | 0.631 |

**Break-even.** Hold the token weight at 10% and move the other 90% between regret and GPU time. For policies using the same proposal tokens as exhaustive search, the break-even regret weight is 0.90 × (1 − g) / (1 − g + r), using macro normalized GPU fraction g and normalized regret r. The live pair beats full execution only below a 38.6% regret weight. The schedule-adjusted trio needs less than 54.7%. Beating full execution alone does not imply beating the default or other alternatives.

**What the uncertainty estimates bought.** Historical radii plus half the component disagreement covered 15/24 endpoints. The live heuristic chose the lowest forecast, then the most optimistic remaining lower bound. It cut the raw pair's mean regret, but in three groups both bets went to the same rate. A conservative rule keeping every candidate whose interval overlapped the best upper bound kept all six in every group. This provides no useful elimination guarantee.

**Why reducing LLM context was insufficient.** Shortlisting removed two-thirds of the candidates. For eight matched raw ranking calls, it cut tokens from 4,910 to 2,670 (45.6%) and warm inference from 19.77 to 6.89 device-seconds. With the shared 2,190 proposal tokens, the reduction was 31.5%. Training targets were identical when both policies finished one. GPU-time replay differed by only 1.3% in the other direction. This is too small to establish a runtime difference. The smaller prompt ruled out every primary winner. Qwen on the full pool chose the lowest current loss each time. Both single-finalist hinted policies chose the hybrid's minimum every time.

**Sensitivity.** Full execution tied the conservative rule at the original and accuracy-first weights. The cost-first weights favored a single default. Putting 60% on regret and 40% on GPU time favored schedule-adjusted top three by 0.0048 over exhaustive search. That small edge is sensitive to candidate timing. [All search policies](search.json) · [Costs with a menu already supplied](given-pool.json) · [Omit-one-group sensitivity](sensitivity.json)

**Simple ablation after the results.** The adjusted top three were exactly the three cosine candidates in every group. Training only those three directly would match the 0.50% penalty with half the training targets, about 1,437 GPU-seconds and score 0.3335. This explains the ranking result without any learned within-schedule forecast advantage. Direct flat-only training had a 3.29% penalty. [Fixed-menu comparisons](shortcuts.json)

The exact expectation over all 15 uniformly random pairs in each group was a 1.88% penalty, below the live pair's 2.35%. A random pair could also skip the other four prefixes altogether. The hybrid got only 17 of 60 within-group candidate pairs in the correct order, including just 2 of the 12 matched schedule comparisons. The schedule adjustment got 34 of 60 and 8 of 12. These pairs share observations. Treat these comparisons as dependent observations.

A separate [exploratory check](scenario-scores.json) evaluated every subset under four historical joint error patterns, matching learning-rate rank and schedule within each group. The [choices](scenarios.json) were fixed during live execution before reading target suffixes. Covering every historical winner scenario still missed every actual winner, averaging a 2.13% penalty. Historical residuals alone were an unreliable guide to current risk.

## 3 · Can the language model design better experiments?

Qwen picked one of 16 rate/schedule combinations per group before target training. It proposed A4, B4, C4 and D3. The original six-way menus included those choices and their opposite schedules. The live simulator discarded **all four** direct suggestions, including the three that went on to win. This is the clearest failure of the combined pipeline.

A second evaluation gave every designer the same two-run budget. Run the cosine default, run the proposed combination, then deploy the lower primary validation loss. The matched draw excludes the Qwen rate and therefore includes Qwen proposal overhead. The independent uniform draw uses the complete menu. The Gaussian process (GP) ranks all 16 combinations by expected improvement relative to the default using the previous experiment's centered losses. The GP chose 0.000613 cosine every time. The uniform draw repeated A4 once, leaving seven additional configurations to train. The comparison reference includes the default and all distinct suggestions per group. Its winners were A4, B4, C4 and D7. The token denominator here is one Qwen proposal. These scores are comparable only within this table.

| Two-run strategy | Winners | Mean PPL penalty | Dense penalty after selection | Training targets | LLM tokens | GPU seconds | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen proposal | **3/4** | **0.74%** | **0.88%** | 72.09M | 2,190 | 955 | 0.412 |
| Independent uniform | 1/4 | 1.47% | 1.96% | 72.09M | 0 | 1,026 | **0.396** |
| Historical GP | 1/4 | 1.84% | 1.58% | 72.09M | 0 | 1,041 | 0.467 |
| Matched nonduplicate draw | 0/4 | 2.93% | 1.73% | 72.09M | 2,190 | 968 | 0.838 |

Qwen had the lowest loss penalty at the matched training budget. The uniform draw narrowly won the original weighted comparison because it used no LLM tokens. Qwen led the four two-run methods under the accuracy-first and zero-token-weight preferences. Holding the 2:1 quality-to-GPU preference ratio fixed, the Qwen and uniform scores cross at an LLM-token weight of about 8.5%. Below that weight Qwen is preferable in this pilot. The independent draw improved over the default in all four groups, Qwen in three. There is just one draw per group. Different concurrency for the extra runs can affect estimated GPU time, even at identical target counts. [Designer receipts and scores](designers.json)

**Using the original six-candidate reference instead**, the default plus Qwen's suggestion would retain three winners at a 0.57% mean perplexity penalty, 66.7% fewer training targets and 66.8% less estimated GPU time. Its 0.305 score beats the original exhaustive score of 0.331 under this retrospective comparison. The original pool was constructed using Qwen's proposed rates. This observation motivates a new experiment with an independently fixed reference pool.

## Why the forecast failed under transfer

After inspecting the eight live results, we added a [generalization check](gap.json) using the saved checkpoints. Each training measurement uses 65,536 uniformly spaced non-overlapping byte targets with dropout disabled. Validation uses all complete 64-target chunks. No weight updates or test-split reads were involved.

| Group | Expected improvement from hybrid | Actual training improvement | Actual dense validation improvement |
|---|---:|---:|---:|
| A | 0.432 | 0.482 | 0.384 |
| B | 0.459 | 0.417 | 0.298 |
| C | 0.277 | 0.348 | 0.106 |
| D | 0.254 | 0.280 | 0.107 |
| Mean | 0.355 | 0.381 | 0.224 |

* Validation improved from 20% to completion in all 24 cases. Training loss improved more in every case. The average gap widened from 0.088 to 0.246. The mean hybrid forecast was closer to training improvement than validation improvement. The primary validation gain was 0.232, so increasing the validation sample did little to resolve the discrepancy.
* Early speed was a poor guide to remaining validation gain. Both state-space groups gained only about 0.106 on dense validation. The hybrid predicted above 0.25. The models consumed 8.2M to 9.8M targets drawn with replacement from training texts of only 0.60M and 0.89M bytes. Repeated exposure and saturation are plausible explanations. This study simultaneously changed the datasets, architectures and budgets, so it cannot isolate a cause.
* The hybrid endpoint MAE was 0.1088 on the mixer and 0.1551 on the state-space model. Adaptive alone was better on the mixer (0.0618) and the power law was better on state space (0.1202). Removing explicit speed features from the historical ridge gave 0.0842 and 0.0851. The average curve advantage of the hybrid did not translate to good relative rankings.

## Next decision

Use the Qwen proposal plus default as the practical pilot, with a uniform draw as the matched budget control. Keep the forecast in observation mode. For the next prospective test, freeze the no-speed ridge, the blend and a model predicting the change in the training–validation gap from prefix-only train/validation pairs and data reuse. Cross several seeds, text sizes, schedules including delayed decay, and both durations independently. Give every designer the same independently sampled candidate pool for the ranking study. Keep proposal quality separate. Require beating random pairs and a direct cosine-only menu on both regret and the predeclared cost function before enabling automatic elimination.

## Audit and reproducibility

* This is an engineering pilot with four selection groups and one seed each. There are no independent confidence claims. Repetitions, query points, rank permutations and policy variants share data. The unseen test concerns predictor transfer to two new small byte models. No frontier API was evaluated. Qwen3-14B ran entirely on the pod using [verified local weights](weights.json), greedy BF16 decoding with constrained response formats and two fixed orderings for ranking. The proposal used one shuffled menu per group.
* Freeze and target plan were pushed in 1f33e9e. The decision gate in 5e5dddf fixed 43 rules before suffix collection, including two proposal rules evaluated separately. The 43-policy search report includes the other 41 plus two staged rules specified in the gate. Cost and audit code was saved in 6dd730d. Separate scenario decisions were saved in 34f0167. The generalization diagnostic, added after the live wave, is in fb2e4c1. The direct fixed-menu ablation followed the primary outcomes.
* Two NVIDIA A100-SXM4-80GB GPUs ran Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and Transformers 4.57.3. Both GPUs passed actual parameter counts, causal forward and gradient checks, exact checkpoint restoration and intervening-sibling isolation for both architectures. An initial supplemental test collection failed on a missing analysis import. Syncing the dependency resolved it. All 64 transfer tests then passed on the GPU host, plus eight additional scoring and diagnostic tests. No training attempt failed or was excluded.
* All 31 runs completed, totaling 280,166,400 training byte targets. Training the primary pool consumed 216,268,800 of those targets. Primary prefix, live, first audit and second audit waves took 305.61, 398.36, 365.55 and 368.28 wall seconds on two GPUs. The first two waves used 703.97 seconds versus 1,437.80 for all four. The seven extra proposals took 494.16 seconds including dense scoring. For the extra runs, allocate the wave across training and dense scoring by their elapsed shares and charge only training to the proposal policy. The first prefix through the end of extra proposals spanned 2,033.39 seconds including intervening tasks. The audit intentionally consumed the rejected runs' compute.
* An illustrative $4.39 per dual-GPU hour puts the live training plus warm proposal near $0.86, full primary near $1.75, and a replay of the default plus a Qwen proposal near $0.58. These are workload estimates. The pod stayed running and no invoiced saving is claimed. Cold Qwen loads and warmups for both phases added 55.28 summed device-seconds. Architecture profiles used 38.77 summed device-seconds. The 24 primary dense audits and later gap checks used 21.87 and 48.35 summed worker-seconds respectively. Local numerical forecasting took about 0.20 seconds. Environment checks, model acquisition, earlier training, launch gaps and archival are outside the policy costs.
* The [pod manifest](pod-files.sha256) verified 298 files. The snapshot adds 13 corpus files. Every saved final checkpoint reproduced its recorded primary loss exactly on the GPU. An independent rerun of the scoring commands matched all generated JSON and HTML byte for byte. The desktop and phone-size browser checks covered all 24 runs and 13 forecast choices.
* GitHub verified the size and digest of all 39 release assets. Downloading all 37 compressed parts into a fresh cache verified all 311 files (4,047,663,223 bytes) against the Mac. The archive includes 66 complete checkpoints for four device profiles and two states per training run. The [receipt](../../catalog/artifact_snapshots/transfer-cost-2026-12-27.verified.json) is committed with the catalog.
* The Mac passed both source-map JSON checks and both structural validators. Pytest passed 718 tests with 58 skips, 82 subtests and one CPU-count warning. Unittest discovery passed 167 tests. The suites overlap. Three local SSH monitor clients stopped returning output during the long jobs. They were closed after a fresh connection verified remote completion, and all 298 pod files were checked again in place.

### Replay on a checkout with the verified supplement

Run from the repository root. Use a fresh output directory because the scripts preserve earlier outputs. The two report folders containing the forecast bundle and this study's issued predictions are versioned in Git. To explore the interactive report alone, open the local HTML without restoring checkpoints.

```sh
Z=transfer-cost-2026-12-27
U=runs/$Z
V=reports/$Z
OUT=$(mktemp -d)
cp -R "$V/proposal" "$V/ranking" "$OUT/"
for f in freeze weights plan prefix-wave issued gate scenarios; do cp "$V/$f.json" "$OUT/"; done
cp "$V/pod-files.sha256" "$OUT/"
.venv/bin/python -m scripts.transfer_results "$U" "$OUT"
.venv/bin/python -m scripts.transfer_scenarios "$OUT" "$U"
.venv/bin/python -m scripts.transfer_shortcuts "$OUT"
.venv/bin/python -m scripts.transfer_diagnostics "$OUT" "$U"
```
