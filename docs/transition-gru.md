# A single forecast of when learning accelerates

Prospective development pilot, December 26, 2026. The [previous GRU study](../reports/architecture-study-2026-12-26/README.md) found large, seed-dependent timing errors and suggested looking at 15% of training. Use its findings only to choose design and metrics. This study trains fresh GRUs for both development and evaluation.

## Locked comparisons

1. Fit a time shift from the recipe and observed validation losses. At step 120 compare with a shared curve interpolated between neighboring learning rates. Primary timing measure is absolute error in the end step of the largest observed 40-step loss drop within the common future window. The possible end steps are 240 through 800. Resolve a tie to the earliest step and report tied and nonpositive maxima. This grid cannot locate an earlier transition.
2. Compare that same loss-based model at 120 versus 40, then 160 versus 120. Each forecast uses one fixed cutoff. Compare mean absolute validation loss error equally over the 16 common queries at steps 200 through 800 every 40 steps. Report endpoint loss error and the number of runs within 5% relative byte perplexity at the endpoint and throughout that window.
3. At 120 compare timing with gradients and Adam moments against timing with losses alone. Assess seed discrimination by ordering every seed pair within a learning rate and schedule at each future query. Give a predicted tie half credit, exclude true ties, and also show step 280 and endpoint credit. Test gradient and Adam blocks separately as diagnostics. Include direct residual regression with and without state. As an inexpensive diagnostic, compare the ordering implied by the most recent validation loss at each cutoff.

Group by the six held-out peak rates. Enumerate 6^6 paired bootstrap samples of these groups with replacement. Treat intervals as sensitivity to the chosen rates. Schedules share a warmup, seeds are repeated across schedules, and the 16 times on a run are correlated. No generalization to different architectures, new data, or actual compute savings is tested here.

## Population and information boundaries

- Four-layer width-270 GRU, 1,894,320 parameters, pinned WikiText-2 bytes and fixed validation slice, AdamW, 512 training and 2,048 validation byte targets, 800 updates, 40-step warmup. Keep both flat and cosine schedules and four seeds per rate. The seeds for rate index j start at 98000 + 10j for development and 99000 + 10j for targets.
- Fit only on 40 completed development runs at .00031, .00055, .00092, .00158, .00265. Evaluate all 48 fresh runs at .00038, .00049, .00073, .00112, .00142, .00202. Keep excluded profiles separate. Retain every attempt and failure. No selection based on target suffixes.
- Average the four seeds at each development rate and schedule. Interpolate these means linearly in log learning rate. For every development label, omit the entire rate and extrapolate linearly at the two boundary folds. Fit the best time shift in steps from −160 to +160 on a four-step grid by squared error against that held-out curve. Train ridge regression with fixed penalty 10 on these shift labels or directly on the 16 residuals. Linear tail extension beyond step 800 uses steps 680–800 of the reference.
- Features comprise log learning rate, schedule, visible validation losses at 0 and each 40-step interval and deviations from the reference. State variants add six gradient and/or six Adam statistics at completed visible updates, before restoring any checkpoint. The fitted bundle's generic timing description mentions training-loss telemetry. The executed collector supplies **no training-loss features**. Verify the actual feature names and masks in the saved model. Stored coefficient sizes match across blocks, active feature counts differ.
- Store the model and seal the development hashes before starting evaluation. Each target stops at 40, 120 and 160 to save complete state and issue seven forecasts from a copy of the permitted prefix. Save and hash them before the next training update. Models receive no run IDs, seeds, predictions from earlier cutoffs, future measurements or other target runs. All seven methods share one physical training trajectory per target. No hyperparameter search on the test panel.

## Replay without GPUs

Follow the [local handoff](local-handoff.md) to restore the snapshot and original text data. With this checkout and its virtual environment active, run the following from the project root. Replay requires NumPy. The verifier hashes checkpoints and reads the recorded CUDA checks. It never deserializes the GPU checkpoints.

```sh
set -e
root=runs/transition-gru-2026-12-26
out=$(mktemp -d)
python -m scripts.verify_transition --self-test
python -m scripts.verify_transition "$root" > "$out/audit.json"
python -m scripts.transition_results "$root" "$out"
python -m scripts.transition_diagnostics "$root" > "$out/diagnostics.json"
for file in metrics.json scores.csv diagnostics.json
do
  cmp "$out/$file" "reports/transition-gru-2026-12-26/$file"
done
```

## Repeating the fixed design on two authorized GPUs

Use the existing project-local environment with CUDA Torch and pinned text in `data/gpu-poc-text-20261120`. Keep an independent copy of the source version, model lock and records. A repeat uses the same seeds. For new scientific evaluation, choose fresh rates and seeds before viewing outcomes, and update the independent plan checks.

```bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$(mktemp -d runs/shift-repeat.XXXXXXXX)
mkdir "$root/logs"
.venv/bin/python -m pytest tests/test_transition_fit.py tests/test_transition_state.py tests/test_architecture_models.py
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m scripts.transition_preflight "$root" "$gpu" > "$root/logs/pre$gpu.log" 2>&1
done
bash scripts/transition_stage.sh "$root" development
```

Examine both restoration and profile receipts, development completion, and the saved model. Verify the source and development hashes and archive the seal off the pod before starting targets. Copy sealed checkpoints and results to local storage during training. Keep partial attempts, including errors, under their original run IDs.

```bash
bash scripts/transition_stage.sh "$root" targets
```

After completion, compare every remote file to its local copy by SHA256 before stopping an ephemeral pod. Run the verification, scoring and publication steps locally.

## Separate exploratory replay

After inspecting the results, we tested a model of differences among seeds of each development recipe. It centers the training labels and inputs on the four-seed group, clips features at three within-group standard deviations, and regularizes by the number of development rows. These changes were made together. The loss-only version needs only visible validation loss, schedule and learning rate. Every target uses a reference estimated by interpolating the development means, with no observations from other targets.

Use the same `root` and `out` as the replay above. The earlier architecture snapshot is required for the second panel. These commands generate the separate model and predictions and check them against the report.

```sh
old=runs/architecture-study-2026-12-26
python -m scripts.transition_centered "$root" "$out"
python -m scripts.transition_recheck "$root" "$old" "$out"
python -m scripts.transition_alignment "$root" "$old" "$out"
for file in centered.json centered-predictions.jsonl recheck.json alignment.json
do
  cmp "$out/$file" "reports/transition-gru-2026-12-26/$file"
done
```

For one new 800-step run of the same architecture, use the loss-only predictor from the repository root. Supply the step 0, 40, 80, 120 and 160 validation losses, plus peak LR and schedule. Shorter inputs of length 2 or 4 select the 5% or 15% model. The returned validation loss predictions cover steps 200 through 800 in steps of 40. Inputs must have the same evaluation definition as training.

```python
from pathlib import Path
from tdmodel.horizon_metrics import read
from scripts.transition_recheck import loss_only

model = read(Path("reports/transition-gru-2026-12-26/centered.json"))["predictor"]


def forecast(lr, schedule, observed_losses):
    loss, reference, shift = loss_only(model, lr, schedule, observed_losses)
    return dict(steps=list(range(200, 801, 40)), nll=loss.tolist(),
                recipe_reference=reference.tolist(), shift_steps=shift)
```
