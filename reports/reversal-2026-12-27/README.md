# When should we trust an early training lead?

27 December 2026 · Exploratory GPU experiment · [Editable proposal](../../docs/early-leaders.docx) · [Markdown](../../docs/early-leaders.md) · [Offline explorer](explorer.html) · [All comparisons](tables.md)

**Keep the two-rate shortlist for another test. Leave automatic stopping off.** The primary predictor caught three endpoint events in 24 alerts. It lost to gap ratio, the 75/25 hybrid and a simple exposure rule on the main selection metric. The strongest shortlist retained 31 of 32 winning rates. A recipe rule devised afterward retained all 32 without reading the curves. A fresh comparison against that cheap rule is the next test of whether measuring progress adds value.

## Decision and results

At 20% of training, rank four peak learning rates once. Finish one or two and use the lower final validation loss among the finishers. Regret is the difference between that loss and the best of all four, in nats per byte. Low regret rewards avoiding costly mistakes, even if a method loses several close contests. Counts below are the number of four-way comparisons in which the best final rate survived.

| Policy | One kept | Mean regret | Two kept | Mean regret |
|---|---:|---:|---:|---:|
| Primary reversal blend | 17/32 | 0.02788 | 20/32 | 0.00866 |
| Gap ratio | 16/32 | 0.02313 | 22/32 | 0.00449 |
| 75% gap ratio + 25% Qwen | 18/32 | 0.01788 | 23/32 | 0.00421 |
| Qwen3-14B alone | 9/32 | 0.03595 | 18/32 | 0.02795 |
| Lowest validation at 20% | 12/32 | 0.03296 | 21/32 | 0.02419 |
| Fixed exposure rule | 22/32 | 0.02523 | 27/32 | 0.00663 |
| Regression without explicit reuse | 19/32 | 0.00961 | 27/32 | 0.00119 |
| Separate training loss and gap forecasts | 14/32 | 0.01386 | 31/32 | 0.00046 |

The [primary test](../../scripts/reversal.md) required lower mean regret with one finisher than all five controls. It failed. Every paired 95% resampling range against those controls included zero. We resampled the 16 settings after averaging each pair of seeds, 10,000 times. Two books and two architectures recur. These ranges describe sensitivity within this grid. They cannot quantify transfer to other tasks.

The last two rows were chosen for discussion after comparing the 19 sealed policies. The first had the lowest one-finisher regret and lowest endpoint MAE of the eight new variants (0.06834). The second missed only R071 with two finishers. Its shortlists contained 32/32 winners on denser validation, but choosing the finalist by the original probe deployed the dense winner only 30/32 times. Mean dense regret was 0.000073. Those extra evaluations use the same validation text. No test split was scored.

## What went wrong

* **Deterioration was rare.** We required validation to end more than 0.01 above its own 20% value while training loss fell. Three of 128 runs met both conditions, all on Moby Dick with the state-space model, 2,560 updates and 20 passes. This pattern is consistent with overfitting. The observations cannot identify its cause.
* **Risk concentrated on the recipe.** The primary risk threshold of 0.5 flagged exactly the 24 state-space runs at 20 passes with rates of at least 0.00260. Precision was 12.5%. Its Brier score of 0.10150 was worse than always predicting the historical frequency of 12/192 (0.02441). All historical events came from one architecture at 25 passes. Even the two promising ranking variants missed all three events at that threshold.
* **Timing remains unresolved.** The [supplementary forecast](onset.json) predicted the first of two consecutive checks satisfying both conditions. No run qualified, so onset error is undefined. See [timing results](timing.json). An isolated endpoint can disappear with another few updates or a different validation sample.
* **Changing rank was common.** Twenty of 32 early leaders lost, 15 by more than 0.01. Of those 15, only one also deteriorated by the endpoint definition. A competitor can improve more quickly while the leader keeps improving. The primary predicted all 15 material reversals and raised ten false alarms. Switching on any predicted advantage improved 15 choices and worsened 12. On state-space models it cut regret from 0.05900 to 0.00763 versus the early favorite. On mixers it raised it from 0.00692 to 0.04813.
* **A simpler explanation remains plausible.** Among the six fixed pairs of rates, the best retained 21/32 winners. After seeing the results, we kept the two highest rates at five passes, the middle two for a mixer at 20 passes and the lowest two for a state-space model at 20 passes. This retained 32/32 here and 13/16 on the [older grid](../gap-reuse-2026-12-27/README.md) when mapping 3.125 and 25 passes to the low and high categories. Neither is independent evidence for that rule. See the [retrospective comparisons](followup.json) and [reproduction test](../../tests/test_reversal_followup.py).

## What we froze and measured

The [plan](plan.json) crosses two new Project Gutenberg texts, Moby Dick and Middlemarch, with two familiar width-128 architectures, a 346,880-parameter causal mixer and a 429,312-parameter EMA state-space model. We ran 2,560 or 5,120 updates, five or 20 nominal passes, two seeds per setting, and four cosine peak rates (0.00167, 0.00260, 0.00410, 0.00640). A nominal pass is training targets divided by training bytes. Batches sample with replacement from nested subsets of 65,536 to 524,288 bytes. Content, size and repetition vary together. Each four-way group shares initialization and batches.

1. Commit `f9b947a` froze the [predictor](../../tdmodel/reversal.py), [protocol](../../scripts/reversal.md) and [scoring](../../scripts/reversal_score.py) before training. [Historical fits](fitted.json) use the earlier [128-run study](../gap-match-2026-12-27/README.md) and 64-run reuse study for the new predictors. We retained the earlier gap weights. The primary weights exposure and rate interpolation at 50%, regression at 25% and neighbors at 25%. The alternatives isolate those components, fit training loss and the gap separately, or remove observations, training loss or explicit pass counts. We also compared two risk penalties and three blends with Qwen.
2. Each model yielded five paired training and validation readings at 0%, 5%, 10%, 15% and 20%. The additional onset analysis was introduced during prefix collection in `bb46ed3`. Commit `3d3c854` sealed the [estimates](issued.json), [Qwen calls](qwen/) and [rankings](gate.json) before any continuation. The hybrid combined standardized scores. Qwen received the raw task in four balanced orders per group. Option A was its top choice in 115/128 calls. We averaged option probabilities over rotations. This tests one forced-choice prompt on one model.
3. We then completed **every** suffix for comparison and logged [21 observations per run](trajectories.json). The GPU replay reproduced both endpoint probes on all 128 restored models exactly and evaluated 19,853,312 additional validation targets. See [scores](scores.json), [failure analysis](diagnostics.json), [audit](audit.json) and [file hashes](pod-files.sha256). No candidate failed or was excluded.

## Budgets and practical impact

Matched methods had identical training targets at each budget, the same four prefixes, the same number of continuations and at most four Qwen queries per group. All fusions reuse Qwen's exact outputs. Total FLOPs and prior development costs differ. Across 32 decisions, completing one costs 100,663,296 targets (40% of exhaustive training) and two cost 150,994,944 (60%). The 40% saving for a two-rate shortlist is a **replay projection** shared by every ranking. We spent the full 251,658,240 training targets to audit the choices.

Warm Qwen inference took 14.98 GPU-seconds and 88,128 input plus 128 output tokens. Loading took another 23.00 seconds summed across devices and warmup 1.12 GPU-seconds. The eight numerical variants together took 0.028 CPU seconds for 128 runs, the gap suite 0.022, with zero LLM tokens. Historical training of the 192 reference runs used 576,716,800 targets. A deployment would need to reuse that history or account for collecting it.

At $4.39 per dual-A100 hour, the separate fits with two finishers project to $0.862 versus $1.431 for training all four. A recipe-only policy can start just two and cost $0.716. These estimates allocate measured stage time proportionally, add warm queries and assume equal utilization. They exclude provisioning, idle time, loading, setup, CPU, history and audit. The [cost report](cost.json) includes an illustrative score averaging 60% normalized regret, 30% relative GPU time and 10% relative LLM tokens. Different priorities can change the ordering. These are projected costs, separate from actual provider billing.

**Proposal.** Freeze the separate fits, regression without explicit reuse and the new three-case rule, then compare them on new books. Pair a metadata-only fit with the same learner given early measurements. Measure actual pruning time and test loss. If screening cannot beat cheaper direct choices, drop it. The [proposal](../../docs/early-leaders.md) requests an eight-GPU-hour measurement pilot before a larger replication. No follow-on compute has been launched. General training simulation remains unproven.

## Reproduce and verify

Two A100-SXM4-80GB GPUs ran Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and Transformers 4.57.3. The [Qwen revision and checksums](weights.json) cover 16 public model files. The first device tests missed `configs/branch_smoke.json` (two failures per device). After copying it, 63 checks passed per device. The archive retains both attempts. Eight preflight checks covered exact restoration, isolation of sibling continuations, unchanged parents and falling development loss. Four workers per device ran the [prefix](prefix-wave.json) and [continuation](finish-wave.json) stages in 1,173.82 wall seconds combined, 2,347.65 allocated GPU-seconds for 491,520 updates.

The [private release](https://github.com/g4nesh/td-model/releases/tag/reversal-2026-12-27) contains 728 verified study files, including 264 checkpoints, and 14 corpus files. All 12 compressed parts were streamed back and matched by SHA256. All 742 members matched the local files. See the [manifest](../../catalog/artifact_snapshots/reversal-2026-12-27.files.json) and [receipt](../../catalog/artifact_snapshots/reversal-2026-12-27.verified.json). Public Qwen weights and the Python environment are separate.

Run from a clean checkout with project dependencies. The local audit hashes checkpoints and checks the GPU receipts. It does not repeat GPU inference. The report-only commands after the cost calculation can also be run without the archive.

```sh
python3 scripts/local_handoff.py --tag reversal-2026-12-27
D=reports/reversal-2026-12-27
R=runs/reversal-2026-12-27
.venv/bin/python -m scripts.reversal_audit "$R" "$D"
.venv/bin/python -m scripts.reversal_cost "$R" "$D"
.venv/bin/python -m scripts.reversal_diagnostics "$D"
.venv/bin/python -m scripts.reversal_tables "$D"
.venv/bin/python -m scripts.reversal_followup "$D"
.venv/bin/python -m pytest tests/test_reversal*.py
```

Both source maps parsed and both protocol structure checks passed. The Mac suite reported 902 passed, 70 skipped, 102 passing subtests and one CPU core-count warning. Unittest ran 210 tests successfully. The report and cost checks reproduced the saved outputs. The editable proposal was rendered and inspected in LibreOffice. To regenerate a separate editable draft from Markdown, use a Python environment with python-docx and run `python -m scripts.reversal_document docs/early-leaders.md my-copy.docx`.
