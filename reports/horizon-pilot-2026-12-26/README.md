# How much can we forecast after 5% of training?

[Explore the first 80 runs](replay.html) · [Explore the longer 40](extension.html) · [Larger public models](marin.md) · [Design and execution](../../docs/horizon-pilot.md)

Open either HTML file locally. Each replay starts with the observed prefix and frozen forecast. Reveal the measured future one point at a time, switch between matched seeds, and compare every method. The first example uses the first recipe, longest cosine cohort and lower seed, independent of its error.

**A frozen 50/50 blend of a historical curve and a schedule-aware power law reduced trajectory error by 21.4% on 40 fresh 1,200-step runs.** With only 5% observed, it stayed within 5% relative perplexity at all 19 future measurements on 29 runs. It missed every high-rate flat-schedule endpoint. That failure and the [larger-model transfer test](marin.md) point toward modeling systematic late errors before collecting more optimizer statistics.

## What the experiment measures

A tiny two-layer, width-64 byte transformer trained on the pinned WikiText-2 text. At 0%, 1%, 2.5% and 5% we measured mean natural-log loss on the same 2,048 validation byte targets. Some methods also use gradient, Adam and loss-distribution summaries at 5%. Each method predicts 19 values, one every five percentage points from 10% to 100%, from a single cutoff. There is no subsequent update. We trained each run to completion only after writing, hashing and backing up its forecast bundle.

Trajectory error below is mean absolute loss error over all future points, in nats per byte. The last point is the endpoint. A 5% hit requires the ratio of predicted to actual byte perplexity to be between .95 and 1.05. All-19 requires this at every measured point in that run. A run can miss this strict criterion because of a single bad early point.

## First panel

The [first lock](lock.json) covers 2,320 forecasts or 44,080 loss predictions. The development history was 192 completed 200- or 400-step trajectories, with a separate panel of 12 runs at 600 for the calibrated variants. The 80 targets use five new log-midpoint rates crossed with two unseen weight decays. At each of the ten recipes we collected two 400-step cosine trajectories and two 800-step starts each continued on three schedules. This gives 40 distinct starts. Bootstrap intervals describe variation across recipe groups conditional on this design. The shared rates and initializations matter.

### Longer targets, 60 runs at 800 steps

| Method | All 19 MAE | 25–100% | Final MAE | Final within 5% | All 19 within 5% |
|---|---:|---:|---:|---:|---:|
| Elapsed steps, clamped at 400 | .05280 | .05589 | .09832 | 0 | 0 |
| Primary schedule power law | .02151 | .01948 | .02463 | 58 | 37 |
| Cumulative learning-rate anchor | .01275 | .01175 | .01767 | 58 | 49 |
| Anchor plus first-point state | .01289 | .01175 | .01767 | 58 | 45 |
| Anchor plus full state curve | .01817 | .01563 | .01965 | 58 | 33 |
| Anchor including 600-step data | .01193 | .01076 | .01650 | 58 | **52** |
| 50/50 anchor and power law | **.01127** | **.00969** | **.01048** | 58 | 46 |

**The primary law beat elapsed time and lost to the strong anchor.** The latter projects a historical flat-schedule curve using accumulated learning rate and extends its tail as an inverse square root. Elapsed interpolation runs out of reference data after 400 updates. The projection keeps forecasting improvement. Several learned response surfaces failed badly, including .34668 trajectory MAE for the anchored surface.

**The blend was an exploratory winner among 29 methods.** It cut trajectory MAE by 11.6% versus the anchor, winning 7/10 recipes. The paired descriptive interval for the absolute gain was −.00246 to +.00496. The endpoint gain was .00719, interval +.00212 to +.01275. The two components made opposite signed endpoint errors on average (+.01361 and −.01384), leaving the blend at −.00011. Their cancellation could be horizon-specific. It brought 42/60 endpoints within 1%, versus 18/60 for the anchor. Only one blend run stayed within 1% at every point.

* On the previously unseen linear decay schedule, the blend achieved .01088 trajectory and .00746 endpoint MAE. All 20 endpoints and 16 complete curves were within 5%. On flat schedules the calibrated anchor was strongest. Linear and cosine endpoint differences averaged only .00055 in absolute value. Accurate curves alone give limited evidence of schedule discrimination.
* At 400 steps, matched interpolation already achieved .01508. The first-point state correction improved this to .01478, and decreased the number of curves within 5% throughout from 14 to 12. The primary law scored .02279.
* At 800 steps, the full state model ranked the final losses of the two seeds correctly in 24/30 schedule comparisons. The scalar correction got 18/30. True endpoint differences averaged .00980 in absolute value. The gap MAE was .00858 with state and .00969 with the scalar prefix alone. Three schedules repeat the same ten start pairs. Full-state absolute forecasts were worse than the plain anchor, and at 400 steps the ranking advantage disappeared.

[All 29 methods and 6 scopes](all-methods.csv) · [Paired results by recipe and by peak rate](long-panel.json) · [Audit](audit.json) · [Manifest](manifest.json)

## Replication at 1,200 steps

The [second lock](extension-lock.json) covers 1,360 forecasts or 25,840 loss predictions. After the first panel, we designated the blend versus anchor as the primary comparison and locked that choice before any of the new 40 targets resumed. Ten new rates at the log thirds, weight decay .075 and 20 new starts were used. Each start has a flat and a cosine continuation. The same portable model produced all 29 original methods without refitting. Five additional methods use findings or completed labels from the 800-step panel. They have a different information budget.

**The preselected blend held up on average.** Compared with the strong anchor, mean trajectory error fell 21.4% and endpoint error fell 28.3%. The blend won on full curves for eight of ten recipe groups and on endpoints for nine. The paired 95% descriptive intervals for the reduction in MAE were .00148 to .00734 and .00711 to .01863, respectively. Against the anchor with 600-step data the reductions were 17.7% and 25.4%. The corresponding trajectory interval crossed zero (−.00007 to .00684). With only ten rates these intervals provide limited evidence beyond this panel.

| Method | All 19 MAE | 25–100% | Final MAE | Final within 5% | All 19 within 5% |
|---|---:|---:|---:|---:|---:|
| Elapsed interpolation | .08973 | .10050 | .16415 | 0 | 0 |
| Anchor | .02138 | .02267 | .04694 | 28 | 28 |
| Anchor including 600-step data | .02042 | .02151 | .04506 | 28 | 28 |
| Schedule power law | .02050 | .01886 | .03354 | 32 | 25 |
| **Preselected blend** | **.01680** | **.01630** | **.03363** | **31** | **29** |
| Blend corrected for 800-step bias | .01610 | .01615 | .03339 | 30 | 28 |
| Route by schedule | .01742 | .01751 | .03688 | 31 | 30 |
| Matched residual, scalar | .01880 | .01973 | .03971 | 29 | 29 |
| Matched residual, state | .01824 | .01931 | .03925 | 29 | 29 |

The frozen blend reached 1% endpoint accuracy on 18/40 runs versus 8/40 for the anchor. At 5% it gained only one complete trajectory. Its first-point MAE was worse (.02166 versus .01736) while last-half MAE improved (.01926 versus .02883). The lowest trajectory error among the 34 methods came from correcting the blend with the mean 800-step residual by schedule. Its advantage over the original blend was .00071 with a descriptive interval crossing zero.

### Where the forecast fails

All eight flat-schedule endpoint misses were concentrated in the four highest peak learning rates. They account for 83.4% of the flat schedule's total absolute endpoint error. The split below was chosen after inspecting the errors. It is a diagnostic to test again. Values at 50%, 75% and 100% are mean signed forecast minus observed loss. Positive numbers mean the model underestimated how much training would help.

| Schedule and peak rate | Runs | 50% | 75% | 100% | Final MAE | All 19 within 5% |
|---|---:|---:|---:|---:|---:|---:|
| Flat, below .0012 | 12 | −.00065 | −.00319 | −.00084 | .01490 | 11 |
| Flat, above .0012 | 8 | +.00637 | +.05066 | +.11230 | .11230 | 0 |
| Cosine, below .0012 | 12 | +.00105 | −.00039 | −.00148 | .00672 | 11 |
| Cosine, above .0012 | 8 | +.00079 | +.01275 | +.02213 | .02343 | 7 |

Cosine reached 19/20 endpoints and 18/20 complete curves within 5%. Flat reached 12/20 and 11/20. The high-rate flat forecasts looked close halfway through. Their errors grew in the second half. The same starts under cosine had much smaller errors. This makes the interaction between sustained learning rate and duration a good test for the next model. The comparison does not isolate an optimizer mechanism.

### Did the state predict which seed would win?

**The 800-step signal did not repeat.** Full state and scalar corrections each ranked 10/20 endpoint pairs correctly. The new residual model, trained only on the 40 flat and cosine trajectories at 800 steps, ranked 9/20 with state and 7/20 without it. Those 20 comparisons share ten pairs of starts. State reduced absolute trajectory error by .00056 against its matched scalar model. Their endpoint gap errors were almost identical (.01254 and .01255) and both exceeded the .01238 error of predicting a tie.

The seed-swap control exchanges the two forecasts within a matched recipe and schedule. Positive swap gain means a run's own forecast was more accurate. At 1,200 steps, exchanging the paired-state forecasts increased absolute endpoint error by only about .00003. The state model could be improving a shared prediction for a recipe, with little reliable information about which seed will do better. A small absolute improvement cannot establish seed-specific prediction.

[All methods by schedule and seed](paired-seeds.csv) · [Paired differences](paired-comparisons.json) · [Follow-up manifest](extension-manifest.json) · [Follow-up audit](extension-audit.json)

## Which experiment comes next?

1. **Model the late improvement at sustained high rates.** Keep the blend frozen as a comparator. Fit a correction on prior residuals using cumulative learning rate, the fraction of steps spent near peak and duration. Validate by withholding an entire duration. Then predict fresh 1,600-step flat and cosine runs at new rates on both sides of .0012. Score the upper-rate flat group separately before looking at results. Include the original anchor, blend and simple schedule-only bias correction.
2. **Test transfer with and without a few full runs.** In the [Marin study](marin.md), a size and token law reached 27/38 endpoints within 5% with no completed runs at the largest size. With three fixed completed calibration runs the archived progress model's endpoint MAE went from .13953 to .01962 on 35 other targets. Repeat on a new family with a predeclared calibration set. Compare against copying the donors' mean curve.
3. **Keep internal measurements as a secondary experiment.** Use more independent start pairs, a larger validation monitor, scalar-only and shuffled-state controls and a second model size. Require a repeatable reduction in gap error versus predicting a tie and in prediction error versus the best plan-based forecaster before expanding telemetry.

These experiments evaluate a monitored validation trajectory. No model weights, token-level prediction distributions, downstream capability or KL divergence are recovered by forecasting mean loss.

## Try the predictor

This [portable JSON model](predictor.json) runs locally with the project dependencies. The [example](example-prefix.json) supplies the known plan and four visible losses. The [result](example-forecast.json) contains 19 predicted losses per method. The `blend` key returns the 50/50 forecast. The `anchor_600` key returns the schedule projection calibrated with additional training history. For byte perplexity use exp(loss).

```sh
D=reports/horizon-pilot-2026-12-26
.venv/bin/python -m tdmodel.forecast_run predict "$D/predictor.json" "$D/example-prefix.json" forecast.json
```

The standalone file supplies 22 paths from the plan and scalar prefix and seven additional methods if the full 60-field state object is included. The plain anchor does not use observed loss values. Five follow-up adaptations live separately in the extension archive. Inputs must match this training setup, validation monitor and timing. The runner accepts peak rates .0003 through .0027, supported schedules and budgets divisible by 200, starting at 400 steps. Measurements here cover only the listed cases. Do not use this fitted file for larger architectures or substitute token loss for byte loss.

## Reproduction and evidence

- Existing `gscion_traj_runs` pod, two NVIDIA A100 SXM4 80GB devices. Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, driver 595.112.13. Training and telemetry ran on CUDA. Numerical forecasting ran on the host CPU (4.95 s and 1.78 s). All retrospective Marin fits ran on the Mac CPU. The [prior hardware record](../trajectory-gpu-2026-12-26/README.md) and new receipts document the runtime and timings.
- [Collector](https://github.com/g4nesh/td-model/commit/bb7059f) · [First forecast lock](https://github.com/g4nesh/td-model/commit/cf04031) · [Export and second lock](https://github.com/g4nesh/td-model/commit/b52f1b0) · [Analysis and verification](https://github.com/g4nesh/td-model/commit/061e39c). CPU verification compared the first predictions with a standalone replay to within 2.67e-15. The first forecast manifest omits the hash of one transitive helper, `trajectory_gaps.transform`. Its code matched the archived historical digest. The second manifest includes the helper.
- CUDA deterministic restore and sibling-order checks passed on each device. The two profile runs matched uninterrupted training and were excluded. The 12 calibration trajectories were used only for the specified methods. The first panel’s GPU workers logged 1,541.7 seconds in total including profiles, calibration, prefixes and continuations. The second panel added 1,124.8 worker seconds. Together this is about 0.741 GPU-worker hours. This counts concurrent workers separately and excludes idle pod time. The continuation windows were 19:55:26–20:06:15 and 20:11:49–20:21:03 UTC on December 26. Both reached every planned endpoint. The extension audit matched each of the 25,840 forecast values within 3.56e-15 and reproduced the full scoring table.
- Both JSON source-map checks, structural study and forecasting validators, 341 local pytest tests plus 46 subtests and 66 unittest checks passed. There were 15 local skips and one joblib CPU-count warning. The pod ran 29 first-panel tests and 13 extension tests. These checks validate implementation and recorded evidence. This small developmental comparison has no claim to universal transfer, calibrated uncertainty, KL prediction or measured compute savings.
- [First 557 pod files](pod-files.sha256) · [Extension files](extension-files.sha256) · [Model replay](model-replay.json) · [Snapshot index](../../catalog/artifact_snapshots/horizon-pilot-2026-12-26.json) · [Private release](https://github.com/g4nesh/td-model/releases/tag/horizon-pilot-2026-12-26). The supplement adds only new artifacts. See [restoration guidance](../../docs/local-handoff.md) for the earlier data and historical runs.

### Check the saved forecasts after restoration

The [verification receipt](../../catalog/artifact_snapshots/horizon-pilot-2026-12-26.verified.json) covers 850 files, 485,139,037 uncompressed bytes and 268 cutoff and final checkpoints. All 25 archive parts were downloaded again and compared with local files. The first panel uses the older trajectory supplement as history. Analysis commands writing files require fresh output paths.

```sh
R=runs/trajectory-gpu-2026-12-26
H=runs/horizon-pilot-2026-12-26
.venv/bin/python scripts/verify_horizon_pilot.py "$H" "$R"
.venv/bin/python -m scripts.replay_horizon_models "$H"
.venv/bin/python scripts/verify_long_transfer.py "$H/extension"
.venv/bin/python -m scripts.horizon_comparison "$H" new-summary
.venv/bin/python -m scripts.forecast_pairs "$H" new-summary
.venv/bin/python scripts/render_horizon_pilot.py "$H/extension" new-summary/extension.html
```
