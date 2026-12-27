# Do GRU forecasts transfer to longer runs and different architectures?

## Before the first target

Compare 19 methods at a single 20% observation budget. The full design, rate lists, data bindings and code hashes are in [plan.json](../reports/hybrid-transfer-2026-12-27/plan.json). Every model sees the same five validation losses at updates 0, 80, 160, 240 and 320. State methods can also use six gradient and six Adam statistics from each of the four nonzero observations. No forecast sees the target seed, future measurements, or a companion run.

* Development comprises 16 GRUs at four rates, two schedules and two seeds. The long reference interpolates mean loss in log learning rate within each schedule. Each training row is contrasted with its other development seed. The model learns corrections to the mean and to a curve anchored at the latest loss. Ridge penalties are 16 on the first eight queries and 32 on the last eight. Two principal components compress the 48 state measurements. Development has eight paired contrasts.
* The primary hybrid equally averages the anchored long reference with a learned correction and a shape from the earlier frozen forecast. It adds quarter-weighted state corrections from the long fit and the legacy PCA model. Large prefix or state mismatches suppress corrections. A loss-only ablation, a direct state model, a shrinkage model, slope adjustment, legacy correction, shape transfer and gated fallback explore different assumptions. The full formulas and constants are in [hybrid_fit.py](../tdmodel/hybrid_fit.py).
* The original 800-step frozen and PCA models have no native 1,600-step interface. We reuse the exact saved weights, preprocessing and learner functions with the same **fractions of the new horizon**. We present the legacy GRU API with a GRU input tag for all three families. For the convolutional model the gradient energy feature refers to the convolutional blocks and norms. We retain actual architectures in the records. These are explicit transfer adapters. Their accuracy is a new question. The additional 16 development runs give the hybrids more training information. Compare to the same-data long reference to isolate that advantage.
* The other controls hold the latest loss constant, fit an inverse power curve on the nonzero prefix, use the earlier reference mean, or add a constant or decaying prefix correction to a reference. The legacy offset variants adjust the frozen and PCA forecasts by the final difference from the old reference at the cutoff.
* Test 72 runs at six new peak rates crossed with three architectures, flat and cosine schedules and two matched seeds. GRU has 1,894,320 parameters, LSTM 1,895,040 and the causal temporal convolution 1,892,160. The latter has four residual blocks with two convolutions each, a receptive field of 61 and no normalization across time. All train on the same pinned WikiText-2 byte stream with 64-token context, 512 training bytes per step, AdamW, 80 warmup steps and a common 2,048-byte validation slice. Only GRU outcomes are used to fit or choose predictors. The short non-GRU restoration profiles are excluded and never used for predictor design.
* Save every attempt, full training state at 320 and 1,600, and all forecast vectors before update 321. A failed or censored run blocks complete-panel claims. No cherry-picking or retries to replace unfavorable data.

## Endpoints and interpretation

The primary comparison is hybrid_primary against recipe_1600 on the two unseen architectures with equal weight. Score mean absolute prediction error in validation NLL across steps 400 to 1,600 every 80 steps. Keep the six rate groups intact for uncertainty. Compare to the old frozen and PCA predictors and show GRU, LSTM and convolution separately. Also report the ten steps beyond 800, the last step, and the fraction within 5% of actual perplexity. The grid is fixed, with six learning rates and just two novel architectures. Paired intervals are descriptive.

Choose an additional hybrid by minimum GRU target trajectory MAE, breaking ties lexicographically. Save the choice before scoring either new architecture. This test shares recipes, seeds and minibatch order with GRUs, and measures architecture transfer conditional on them. The primary comparison is fixed before GRU selection. Pooled leaderboards are exploratory.

## Collection

Restore the previous snapshots, including the frozen 800-step bundle, and run from the repository root. A repeat needs a fresh directory. Pin the plan outside the pod before starting.

```bash
set -euo pipefail
root=runs/hybrid-transfer-2026-12-27
.venv/bin/python -m tdmodel.hybrid_study "$root"
shasum -a 256 "$root/plan.json"
```

Transfer the source, plan, legacy.json and pinned data to the designated container. Use the project-local environment with provider Torch. Check CUDA restoration, causal masking, recorded state and sibling isolation on every device. On a second GPU use the same profile command with CUDA_VISIBLE_DEVICES=1 and the second subdirectory. Inspect profile results before launching development.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$root/logs"
.venv/bin/python -m pytest tests/test_hybrid_engine.py tests/test_hybrid_fit.py tests/test_hybrid_study.py tests/test_transition_state.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.hybrid_preflight "$root"
bash scripts/hybrid_stage.sh "$root" development "$PLAN_SHA256" "$DEVICES"
```

Check the 16 development attempts, copy the model and lock off the pod and verify the hashes before issuing the following command. Preserve every run locally as it finishes.

```bash
bash scripts/hybrid_stage.sh "$root" targets "$PLAN_SHA256" "$DEVICES" "$LOCK_SHA256"
```

## Replay

Verify the full transfer before releasing compute. On the local machine, preserve a copy of plan.json and lock.json under reports with the study name. Run selection before opening the non-GRU outcomes.

```bash
set -e
root=runs/hybrid-transfer-2026-12-27
out=$(mktemp -d)
.venv/bin/python -m scripts.hybrid_results "$root" "$out" --stage select
.venv/bin/python -m scripts.verify_hybrid "$root" "$out"
.venv/bin/python -m scripts.hybrid_results "$root" "$out" --stage report
```

## Run the saved predictor on one prefix

The [inference bundle](../reports/hybrid-transfer-2026-12-27/) on main includes the two fitted JSON models. No checkpoints, training dataset or GPU are needed for inference. Run from the project root.

```sh
report=reports/hybrid-transfer-2026-12-27
.venv/bin/python -m scripts.forecast_hybrid "$report/example-prefix.json"
.venv/bin/python -m scripts.forecast_hybrid "$report/example-prefix.json" --method pca
.venv/bin/python -m scripts.forecast_hybrid "$report/example-progress.json" --method joint_offset
.venv/bin/python -m scripts.forecast_hybrid "$report/example-progress.json" --method adaptive
```

The full-state example is the first flat GRU **development** prefix. The progress example is the first 3,200-step LSTM in plan order, with just the five losses and recipe. Supply a single object with the following fields.

| Field | Meaning |
|---|---|
| steps | 1600 or 3200, planned updates |
| architecture | gru, lstm or tcn, as defined in the study |
| schedule | flat or cosine with 5% warmup |
| lr | Peak learning rate inside the source interval .00031–.00265 |
| loss | Five validation NLLs in nats per byte, from initialization through 20% in increments of 5% |
| state | Four twelve-field snapshots for the nonzero observations, using the same measurement implementation as training |

Omit state for the six progress methods or the retrospective adaptive rule. The 19 original methods use a common schema and require state even when selecting a loss-only control. Use the exact [measurement procedure](../tdmodel/transition_state.py) and [architecture mapping](../tdmodel/hybrid_engine.py). The CLI checks the model and code hashes, rejects extra future observations and returns predicted validation NLL and byte perplexity together. There is no predictive interval or KL estimate.

## Additional tests

The [3,200-step plan](../reports/hybrid-transfer-2026-12-27/double-plan.json) was recorded while the 1,600-step targets were still running. The second panel uses only the same frozen GRU fit, with no access to first-panel outcomes during live prediction. It crosses four new rates with flat and cosine schedules and all three architectures. There is one matched seed per rate. Inherit the three passed CUDA preflights only in the same runtime on the same GPU. Archive the printed plan digest off the pod before starting. Copy the plan with the code and the frozen parent directory. Run in a new directory for each fresh collection.

```sh
long="${root}-double"
.venv/bin/python -m tdmodel.double_collect "$root" "$long" prepare
mkdir "$long/logs"
bash scripts/double_stage.sh "$root" "$long" "$DOUBLE_PLAN_SHA256"
```

All 29 methods issue one forecast after step 640 for updates 800 to 3,200 every 160 steps. Late error covers the ten queries strictly past 1,600. The original 19 methods keep their fractional time grid. Six additional variants compare matching the prefix to an effective learning rate, an earlier or later point on the same trajectory, or both. Four more compare absolute step alignment with a flat or log-time tail, a clock based on accumulated learning rate, and a blend. A fractional curve with a decaying offset remains a simple control. See [progress matching](../scripts/hybrid_progress.py) and [long-horizon rules](../tdmodel/double_horizon.py). Index shifts and extrapolated slopes are heuristics. Disagreement between the two panels can reflect their different rates, seeds and warmup lengths.

## Reproduce secondary analyses

Follow the main selection and audit order above. For a clean replay copy both original plans and the lock from the reports directory into the new output folder. Generate the six 1,600-step offline progress forecasts before scoring the main panel. The original experiment also saved their digest before selecting the GRU challenger. A fresh replay has its own timestamps and receipts.

```sh
set -e
root=runs/hybrid-transfer-2026-12-27
long="${root}-double"
scratch=$(mktemp -d)
out="$scratch/report"
mkdir "$out"
cp reports/hybrid-transfer-2026-12-27/{plan,lock,double-plan}.json "$out/"
.venv/bin/python -m scripts.hybrid_progress "$root" "$scratch/progress"
.venv/bin/python -m scripts.hybrid_results "$root" "$out" --stage select
.venv/bin/python -m scripts.verify_hybrid "$root" "$out"
.venv/bin/python -m scripts.hybrid_results "$root" "$out" --stage report
.venv/bin/python -m scripts.hybrid_progress "$root" "$scratch/progress" --report "$out"
.venv/bin/python -m scripts.hybrid_diagnostics "$root" "$scratch/diagnostic" --report "$out"
.venv/bin/python -m scripts.hybrid_calibration "$root" "$scratch/calibration"
.venv/bin/python -m scripts.double_results "$root" "$long" "$out" "$scratch/double"
cp "$scratch/double/double.json" "$out/"
.venv/bin/python -m scripts.hybrid_one_reference "$root" "$long" "$out" "$scratch/one"
.venv/bin/python -m scripts.hybrid_pca_audit "$root" "$long" "$out" "$scratch/pca"
.venv/bin/python -m scripts.hybrid_figure "$out"
.venv/bin/python -m scripts.double_replay "$long" "$scratch/double" "$out"
.venv/bin/python -m scripts.hybrid_shift_sensitivity "$root" "$long" "$out"
.venv/bin/python -m scripts.hybrid_adaptive "$root" "$long" "$out"
```

Keep the analyses separate.

- Progress replay uses the same 72 saved prefixes without target labels. These six extra 1,600-step forecasts were computed offline. They were sealed live for the 3,200-step panel.
- State diagnostics measure how much of each proposed correction passed the gates, its contribution to absolute error and how often the model ranked two seeds correctly within a recipe.
- Single-reference calibration takes the first seed at rate .001093 in every architecture and schedule. Compare on the 60 other 1,600-step runs and all 24 longer runs. Exclude the other seed at the reference rate too.
- Two-rate calibration takes both seeds at the lowest and highest rate in each architecture and schedule. Compare on the 48 interior 1,600-step runs and all 24 longer runs. No paired comparisons across unequal evaluation subsets.
- Both calibration tests are retrospective. They require target-architecture training. The full budget is six or 24 completed 1,600-step references across three architectures and two schedules. Reusing these runs for analysis adds no new GPU training. Any deployment cost analysis must count them.
- A PCA sensitivity analysis designed after the first panel limits standardized loss inputs or state component scores to ±3, or sets one block to its training mean. These ablations leave the fitted coefficients unchanged.
- The alignment sensitivity grid and adaptive rule were designed after seeing the 3,200-step results. Both JSON reports contain all derived predictions. In the adaptive replay the shift limit is 15% if the current loss beats every same-schedule GRU mean at its halfway point and 7.5% otherwise. No architecture label or additional training is used. This rule needs a new test.
