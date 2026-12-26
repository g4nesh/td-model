# Fresh forward forecasts after the trajectory pilot

Prospective development check of the [earlier findings](../reports/trajectory-gpu-2026-12-26/README.md). Fixed design written before continuing any evaluation run beyond its 5% cutoff. No holdout feedback for model selection.

* Keep the same byte transformer, optimizer, warmup, pinned training text and 2,048 monitored validation byte targets. Generate five unseen peak rates at the geometric means of the adjacent historical rates, crossed with weight decays .05 and .20. This makes ten held-out recipe groups.
* Each group has two seeds per duration and four cohorts. Use 400-step cosine as interpolation and 800 steps with constant post-warmup LR, cosine or linear decay as extrapolation. Decays end at 10% of peak. The 800-step schedules share seeds and identical warmup. The 400-step starts are independent. There are 80 trajectories and 40 distinct starts, not 80 independent recipes.
* Use all 192 archived 200/400-step runs as history. Add a separate calibration panel of 12 runs at 600 steps, the six historical rates and weight decay .1, with one paired start per rate. Calibration shares rates with training, never with evaluation. Two other 200-step profiles check exact restoration and logging against uninterrupted training. Neither profile is used for fitting.
* Save inputs and complete checkpoints at 5%. Forecast losses for 10% through 100% every five percentage points. Require a manifest and prediction lock before every continuation stage. Preserve the predictions off the pod before starting any evaluation suffix. Keep all attempts. No interventions or updates to the forecast after 5%.
* Compare historical interpolation, finite-horizon state corrections, laws based on exposure to scheduled learning rates and regression surfaces. Report equal-weight trajectory MAE, 25% through completion, the last half, final loss and all-point byte-perplexity hit rates. Show results by cohort and paired recipe. These are related exploratory tests with only ten recipe groups. The lowest observed error across multiple paths needs fresh replication.

## Comparisons fixed before continuation

* Compare the primary pooled law `law_schedule_power` against elapsed-step interpolation and the uncorrected cumulative-LR anchor. Prioritize the 800-step cohorts. Evaluate the fresh state test `anchor_first` versus `anchor` separately. The other paths are exploratory. No best-of-grid result is confirmatory.
* `lookup` interpolates historical 400-step mean curves in log peak LR using the same fractional progress, mapping the new linear schedule to cosine. `time_interp` uses absolute steps and clamps beyond the end. `anchor` maps cumulative LR in peak-step units onto the historical flat curve, using a log-time interpolator and a fixed inverse-square-root tail. It uses the matched cosine history directly for 400-step runs. Also test square-root LR exposure and averaging the 400 and 600 projections.
* Compare scalar, full, exponentially damped and first-query-only corrections to the anchor. The corrections fit only historical deviations from other decays in the same rate, budget and schedule. At prediction, interpolate a matched 400-step prefix at a duration-adjusted rate, clamp to support and limit each feature difference to two historical RMS units. The 600 calibration option changes only the reference curve.
* Compare raw step, integrated LR, scheduled LR with late power term and local rate laws, four response surfaces, and three fixed equal-weight averages. Run the laws and surfaces with and without the 12 calibration rows. No model sees other target prefixes as features. Store all forecasts including weak extrapolations.

## Reuse a model with no training data

From the repository root use the project's Python environment. The report
includes a compact JSON bundle of the numerical models. It contains no
target-specific calibrations. Each invocation starts from one visible
prefix and produces 19 loss estimates per applicable method.

```sh
D=reports/horizon-pilot-2026-12-26
.venv/bin/python -m tdmodel.forecast_run predict \
  "$D/predictor.json" "$D/example-prefix.json" forecast.json
```

Use a fresh output file. The example is the first new recipe, first seed,
800-step linear schedule. Substitute the four losses at 0%, 1%, 2.5% and
5%, the complete planned update count, peak LR, weight decay and
`flat`, `cosine` or `linear` schedule. Use the matching byte model, text and
validation windows. An optional `state` field must match the 60 measurements
in the collector. No measured future is accepted. The study covers 400-step
cosine and all three 800-step schedules. The predictor can compute other
multiples of 200 starting at 400 within the historical rate range. Those
other settings have no validation in the fresh panel. The bundle contains
several deliberately weak controls. Do not average the whole method list.

## Reproduce the collection

Use a new directory on the verified provider environment and the original
pinned train and validation files. Restore the previous pilot as `R`.
Use the checks and virtual environment procedure in the previous runbook.
For each sharded step below, run the command once for each index `i` (0 and
1) and wait for both successes before moving to the next stage.

```sh
R=runs/trajectory-gpu-2026-12-26
H=runs/horizon-pilot-2026-12-26
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
.venv/bin/python -m tdmodel.horizon_collect "$H" init
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.horizon_collect "$H" profile --shard "$i"
# Check exact uninterrupted replay, identical warmups, signal and timing.
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.horizon_collect "$H" calibration --shard "$i"
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.horizon_collect "$H" prefix --shard "$i"
OMP_NUM_THREADS=1 .venv/bin/python -m tdmodel.horizon_forecast "$H" "$R"
# Copy the forecast bundle off the pod and commit its lock before continuing.
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.horizon_collect "$H" outcomes --shard "$i"
.venv/bin/python -m tdmodel.horizon_metrics "$H"
.venv/bin/python -m tdmodel.forecast_run export "$H" "$R" "$H/predictor.json"
.venv/bin/python -m scripts.replay_horizon_models "$H"
```

The continuation stage loads only its own trusted, digest-checked cutoff
checkpoints. Both cutoff and final tensors live under `prefix/`. The predictor
receives a strict projection of the prefix JSON recorded before any suffix
ran. Target outcomes are kept separately. A locked forecast hash is an audit
trail, not adversarial isolation. No test split or model-scale transfer is
involved in this panel.

## Follow-up at 1,200 steps

Written after scoring the 800-step comparison and before continuing any 1,200-step run past step 60. This follow-up tests whether the selected blend holds up at a longer horizon. It uses ten new peak rates at the log thirds of the five historical intervals, weight decay .075, and two fresh seeds per rate. Each start is shared between flat and cosine schedules. Forty runs give ten recipe groups. Keep every error and terminal checkpoint.

The primary contrast is the frozen 50/50 blend against the 400-step cumulative-LR anchor on mean absolute validation loss error across all 19 points. The secondary comparator is the anchor averaged with a 600-step projection. Also report final error, 25–100% error and literal all-19 and endpoint byte-perplexity hits. Do not choose the comparison based on its result. The first 29 methods use the exported model without refitting. The blend uses no 600-step outcomes. The extra five are exploratory.

* Route cosine forecasts to the blend and flat forecasts to the calibrated anchor, following the schedule split at 800.
* Subtract each schedule's 800-step mean signed error at each query from either the blend or the calibrated anchor.
* Add paired-seed residual estimates to the latter bias-corrected anchor. Compare early loss differences alone against the same features plus internal state. Fit only on the 40 completed 800-step flat and cosine runs. Inspect both absolute errors and within-recipe seed gap errors. Only one target prefix is visible at inference.

With the previous artifacts in place, run the two worker stages once per GPU as above. Run the single issue stage between them, saving its receipt, parameters and predictions off the host before the outcomes stage. The collector refuses an altered prefix or lock. No prefix, training trace or outcome from the new panel is used for fitting.

```sh
X="$H/extension"
.venv/bin/python -m tdmodel.long_transfer "$X" init
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.long_transfer "$X" prefix --shard "$i"
.venv/bin/python -m tdmodel.long_transfer "$X" issue
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.long_transfer "$X" outcomes --shard "$i"
.venv/bin/python -m tdmodel.long_transfer "$X" score
```
