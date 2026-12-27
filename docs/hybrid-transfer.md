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
