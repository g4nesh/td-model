# Does the generalization gap help Qwen pick a better run?

**The frozen 50/50 hybrid beat Qwen on average but did not pass the prespecified test.** Final validation loss fell from 1.477340 to 1.468597 nats per byte. The policies chose the same run in 30 of 32 groups. A single switch accounted for 99.5% of the improvement. Masking every measured training loss in the numerical model produced the same top picks as the hybrid.

[Explore all 128 runs offline](explorer.html) · [Separate 64-run high-reuse challenge](../gap-reuse-2026-12-27/README.md) · [Original design](../../scripts/gap_protocol.md) · [Decision and inference rules](inference.md)

## What the experiment tested

We trained 128 fresh small byte language models on two new English books, War and Peace and Les Misérables. The grid crossed two previously studied architectures (a causal temporal mixer and a gated exponential-trace state-space model), two widths (128 and 192), and two durations (4,800 and 9,600 steps). Two fresh seeds per cell give 32 four-way choices. In each choice the models shared initialization, sampled batches, validation windows and a 5% warmup. We crossed two peak rates (0.000733 and 0.002123) with flat and cosine schedules. Both books reserve an untouched test partition. Validation was the selection target.

We measured dropout-free training and validation NLL at 0%, 5%, 10%, 15% and 20%, using 8,192 targets per split each time. All models paused after 20% of their updates. The numerical model estimated final validation NLL using predicted training improvement and growth in the validation-minus-training loss gap. The main ensemble takes the median validation forecast across five historical models. The historical fit uses [24 earlier runs](fitted.json) in just four groups. Historical training measurements exist only at the cutoff and the end, with different validation coverage. The new models have 346,880 to 914,304 parameters, substantially smaller than the historical models. Treat forecasts across these scales as extrapolation.

We asked a pinned local Qwen3-14B to choose from the identical menu with training and validation histories. Each option appeared once in each position across four prompts. After undoing the permutations we averaged the conditional letter probabilities. The hybrid combined those scores with the negative numerical endpoint forecast, separately standardized within each menu, with weight 0.5 each. The hybrid produces a ranking. The numerical model supplies the loss forecast.

## How much better was the choice?

One finisher per group. Lower loss and perplexity penalty are better. The penalty averages `exp(chosen NLL − best available NLL) − 1` across groups. The token column counts all LLM inputs and outputs. Only the first two rows constitute the prespecified comparison.

| Policy | Mean validation NLL | Winners kept | Mean excess perplexity | LLM tokens |
|---|---:|---:|---:|---:|
| Qwen alone | 1.477340 | 26/32 | 1.288% | 88,736 |
| **50/50 hybrid** | **1.468597** | **28/32** | **0.280%** | **88,736** |
| Hybrid with numerical train input masked | 1.468597 | 28/32 | 0.280% | 88,736 |
| 25% numerical weight | 1.477299 | 27/32 | 1.284% | 88,736 |
| 75% numerical weight | 1.465907 | 31/32 | 0.007% | 88,736 |
| Numerical ensemble alone | 1.465907 | 31/32 | 0.007% | 0 |
| Qwen given the ensemble forecast | 1.465907 | 31/32 | 0.007% | 88,736 |
| Higher rate with cosine, fixed rule | 1.465907 | 31/32 | 0.007% | 0 |
| Best validation at 20% | 1.475979 | 23/32 | 1.038% | 0 |
| Previous adaptive/curve blend | 1.482289 | 23/32 | 1.702% | 0 |
| Qwen given recipes only | 1.498655 | 24/32 | 3.637% | 32,064 |
| Uniform one, exact expectation | 1.553524 | 8/32 | 9.527% | 0 |
| Complete all four | 1.465834 | 32/32 | 0% | 0 |

* The paired difference (hybrid minus Qwen) was **−0.008743**, with a 95% paired cell bootstrap interval of **[−0.026188, 0]**. Both books improved. The upper limit had to be strictly below zero. With only two changed cells, about 12% of resamples omit both. These are descriptive resamples of 16 related cells, each averaging two seeds. The 32 groups and 192 candidate pairs share conditions.
* G020, a 4,800-step width-192 mixer on War and Peace, changed from low-rate cosine to high-rate cosine and improved by 0.278467. G040, a 4,800-step width-128 mixer on Les Misérables, changed from flat to cosine and improved by 0.001305. Neither longer runs nor the state-space architecture saw a top-choice change. Both changes occurred on the first replicate, which is tied to GPU 0.
* The high-rate cosine recipe won 31 groups, and all 32 on denser validation. The numerical ensemble always chose it. The fixed rule was added after seeing this concentration in the sealed recommendations. It is a diagnostic. This grid cannot establish an advantage over that simple default.
* Scoring the same deployments with all complete, non-overlapping 64-byte validation windows gave **−0.009380**. One group changed its measured winner. For two finishers, deploying whichever had the better original validation loss kept 32/32 winners for the hybrid and 31/32 for Qwen. The numerical model alone also kept 32/32. No dense labels were used for reranking.

[One-finisher paired results](paired-1.json) · [Two finishers](paired-2.json) · [Winner and prompt breakdown](choices.json) · [All trajectories](trajectories.json)

## Predicting the gap and predicting the endpoint are different tasks

The observed gap grew only 0.0133 nats on average. It shrank in 40 runs. The mean validation improvement from the cutoff was 0.4354. Forecasting the size of the remaining improvement was more consequential here than forecasting small gap changes.

| Frozen estimator | Final validation MAE | Final gap MAE |
|---|---:|---:|
| Same gap as at 20%, with fitted training gain | 0.12804 | **0.02113** |
| Schedule-specific historical gap growth | 0.13696 | 0.13139 |
| Growth scaled by exposure and model size | 0.11521 | 0.02763 |
| Ratio model | 0.10616 | 0.03985 |
| Joint ridge | 0.11371 | 0.09546 |
| Joint ridge without early speed features | **0.08579** | 0.08290 |
| Validation-only ridge without speed | 0.20555 | — |
| Gap ensemble | 0.10703 | 0.03856 |
| Same ensemble, training input replaced by validation | 0.10992 | 0.03433 |
| Previous curve blend | 0.15199 | — |
| Qwen numerical answers, separate constrained prompts | 1.48290 | — |

The no-speed joint model is an exploratory endpoint candidate. It produced smaller validation errors despite relatively poor gap estimates. The simple persistence control forecast the gap better than the ensemble. Errors in the predicted training loss and gap can offset each other. Several variants also algebraically cancel the observed training loss when adding the current gap back to training loss. A good endpoint score alone does not establish that measuring the gap improves decisions. Masking removes training input from the numerical branch only. Qwen continues to see both curves.

Qwen chose the first letter on 107/128 raw prompts. None of the 32 menus had a unanimous candidate across rotations. A single presentation selected 10 to 14 winners, depending on order, versus 26 after pooling. In the **separate** digit-constrained numerical task, all 64 first answers were within 0.0001 of the first listed initial validation loss. Thirty copied the first four validation observations within that tolerance. This is a failure of this prompting and decoding setup. It does not tell us how a frontier model would perform. Across 120 frozen rankings there were only 28 distinct vectors of top choices.

[All numerical errors](forecast-accuracy.json) · [Order and copying checks](diagnostics.json) · [Issued estimates](issued.json) · [Locked choices](gate.json)

## Equal compute and deployment costs

Both primary policies receive four prefixes and finish one run per group. This uses 1.6 full-run equivalents instead of four. Across the 32 groups each policy pays **368,640 updates, 188,743,680 training byte targets, 18,874,368 evaluation targets and 88,608 input plus 128 output LLM tokens**. They share exactly the same Qwen calls, totaling 14.93 warm inference seconds. The fitted numerical family took 0.019 seconds of host wall time to issue across all 128 candidates. This excludes setup, fitting, other controls and file handling.

With a common training-time charge across identical work within each group, both policies cost 1,757.98 GPU-seconds, or about $1.072 at an assumed $4.39 per two-GPU hour. Using their individual recorded shares of concurrent waves instead gives 1,770.46 GPU-seconds for the hybrid and 1,770.69 for Qwen. Only work and tokens are matched exactly. Two finishers cost 2.4 run equivalents. Direct design can skip the other three prefixes, retaining all scheduled measurements on the one chosen run.

For the prespecified tradeoff, compute each group's score and then average. Lower is better.

`0.6 × regret / uniform-one expected regret + 0.3 × matched GPU seconds / exhaustive training seconds + 0.1 × LLM tokens / raw Qwen tokens`

Regret is excess validation NLL above the menu minimum. A tied menu contributes zero normalized regret. Qwen scored 0.2855, the hybrid 0.2363, the numerical ensemble 0.1201, the diagnostic fixed recipe 0.0754 and exhaustive search 0.3000. The weights encode a preference and GPU time already includes warm inference. The token term additionally values avoiding LLM usage.

**The audit itself finished all four candidates.** It spent 4,358.75 GPU-seconds in training waves and processed 471,859,200 training byte targets. From prefix launch through the final replay, the pod ran for 41.85 minutes including inference and decision checks, about $3.06 in the price scenario. The 60% reduction in policy training targets is a replay estimate. This batch incurred the full audit cost.

[One-finisher costs](cost-1.json) · [Two-finisher costs](cost-2.json) · [Execution accounting](execution.json)

## Provenance and replay

Two NVIDIA A100-SXM4-80GB devices ran provider PyTorch 2.8.0+cu129 with CUDA 12.9, Python 3.12.3 and Transformers 4.57.3. [Qwen3-14B weights](weights.json) are pinned by revision and digest. The model ran locally without an API. Both devices passed 36 checks each and four exact restoration and sibling-isolation profiles per device. The collection used 32 worker processes across four waves with no training failures. The [audit](audit.json) checks all 749 [pod files](pod-files.sha256), 264 checkpoints including the eight profiles, 64 equal warmup pairs, exact restoration of all 128 final training and validation losses, and 42,807,296 dense validation targets. No candidates were removed.

The [plan](plan.json) was frozen in f2d707d, inference in 6849db4 and all rankings in 0ec1a99 before any continuation. A [receipt source correction](inference.md) distinguished the numerical and letter decoders. No prompts or responses were rerun. Every metric and the HTML explorer reproduced byte for byte in a second scoring pass.

The [private release](https://github.com/g4nesh/td-model/releases/tag/gap-match-2026-12-27) covers both studies. GitHub verified 25 assets. All 23 compressed parts were downloaded, compared byte for byte, and checked against their hashes. Restore verified all 1,132 local members totaling 2,593,405,159 bytes. The two GPU audits were complete and the local files verified before RunPod confirmed the stop of `gscion_trajectory_run` at approximately 07:14 UTC on December 27. The earlier four-GPU job was outside this task.

The Mac passed the two source-map JSON checks and structural protocol validators. Pytest passed 851 tests, skipped 70 and reported a CPU-count warning. Unittest discovery passed 187 overlapping tests. The offline explorers passed phone and desktop checks over all menus, policies and forecasts. The [post hoc opposite-book baseline](book-control.json) is separate from the prespecified analysis.

With the verified [private supplement](../../catalog/artifact_snapshots/gap-match-2026-12-27.verified.json) restored, run from the repository root. The same commands work with the separate challenge tag `gap-reuse-2026-12-27`. Both studies depend on the original profile files. Use the pinned source version if later code changes.

```sh
tag=gap-match-2026-12-27
out=$(mktemp -d)
git archive HEAD "reports/$tag" | tar -xf - -C "$out"
report="$out/reports/$tag"
mkdir -p "$out/replay/$tag"
cp -R "$report/qwen" "$out/replay/$tag/"
for f in corpora fitted weights plan prefix-wave issued gate; do cp "$report/$f.json" "$out/replay/$tag/"; done
if test -f "$report/historical.json"; then cp "$report/historical.json" "$out/replay/$tag/"; fi
cp "$report/pod-files.sha256" "$out/replay/$tag/"
.venv/bin/python -m scripts.gap_results "runs/$tag" "$out/replay/$tag"
.venv/bin/python -m scripts.gap_diagnostics "$out/replay/$tag"
.venv/bin/python -m scripts.gap_book_control "$out/replay/$tag"
```
