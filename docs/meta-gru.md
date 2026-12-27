# Forecasting the last 80% of a GRU training run

This prospective replication tests one published predictor under the same distribution as the [previous experiment](transition-gru.md). It also tests whether a method picked from a larger comparison generalizes to a second set of rates. All measurements are for one 1,894,320-parameter byte GRU, one pinned WikiText-2 training and validation setup, AdamW, 800 updates and two schedules. This experiment cannot establish transfer to another architecture or dataset.

## Decisions before collection

1. Keep the loss-only branch of [the centered fit](../reports/transition-gru-2026-12-26/centered.json) at step 160 unchanged. Verify the file, original inference source and all 48 historical forecasts against pinned digests and fixtures. This model estimates a horizontal shift of the development curve from five validation measurements. It sees no optimizer state. The control interpolates schedule-specific development means in log learning rate. A second prespecified control aligns the final visible loss to the closest point on that curve.
2. Fit additional predictors only on the same original 40 development runs. Exclude every previous target from fitting. Use 12 previously untested peak learning rates between the development endpoints. Each has four fresh seeds, shared across flat and cosine after a common warmup. Count 96 physical runs, 48 paired initializations and 12 rate groups. Profiles repeat earlier engineering checks and never enter the analysis.
3. For each run, observe validation NLL at 0, 40, 80, 120 and 160. State methods can also see six gradient and six Adam measurements at each nonzero observation. Save full state at 160 and seal every method's predictions at steps 200 through 800 in increments of 40 before taking update 161. Save the final full state too. No other target, ID, seed, future measurement or adaptive refit is available to a method. An incomplete panel blocks scoring. Keep every attempt.
4. Primary outcome is the reduction in mean absolute error of validation NLL from recipe mean to the frozen forecast. Average over the 16 future steps, four seeds, two schedules and then 12 rates. Positive favors the predictor. Report rate wins, omitted-rate sensitivity, paired sign flips and grouped uncertainty. Rates are a fixed grid and share one training corpus. Distributional intervals and tests are sensitivity checks under their assumptions.
5. Separately choose one challenger from all methods except the frozen predictor and recipe mean. Rank by trajectory MAE on zero-based rate indices 0, 3, 4, 7, 8, 11 with method name as tiebreaker. Save this choice before scoring the remaining rates 1, 2, 5, 6, 9, 10. Compare that one choice against both reference methods there. The pooled leaderboard, schedule contrasts, endpoint error, timing of steepest future decline, seed ordering and ±5% perplexity hits are descriptive. A win found by searching the pooled table needs fresh replication.

## Method families

- **Timing and simple controls** include the frozen predictor, half its predicted shift, the same centered model with gradients, Adam or both, last-loss alignment and a constant vertical offset. These isolate sensitivity to shift magnitude, state and how a prefix is aligned.
- **Original ridge predictors** use earlier leave-one-rate-out timing and direct residual fits. The previous model bundle is copied intact.
- **New residual models** estimate a seed's departure from the other three at the same development rate and schedule. Compare multi-output ridge, Gaussian kernel regression, same-schedule nearest neighbors, compressed state features and a fixed ensemble. Matched versions compare using loss alone with adding internal measurements. At deployment they use the same interpolated development reference with no access to other targets.
- **Ranking models** train on endpoint order within development recipes. A fixed calibration maps the scalar score to a 16-point deviation. A model can rank seeds well even when its absolute curve error is high.

## Execution

Restore the previous development and transfer snapshots per the [handoff](local-handoff.md). From the repository root in a local environment, use a new directory for a repeat. The freeze command refuses to overwrite an existing experiment.

```bash
set -euo pipefail
root=runs/meta-gru-2026-12-27
dest=reports/meta-gru-2026-12-27
.venv/bin/python -m tdmodel.meta_freeze "$root"
mkdir -p "$dest"
cp "$root/plan.json" "$root/lock.json" "$dest/"
shasum -a 256 "$dest/lock.json"
```

Commit and publish the lock and plan first. Transfer the fixed source tree, three frozen JSON files and pinned text to the designated two-GPU provider container. Keep a second copy of the seal outside that container. Use the current system-site-packages virtual environment and test the actual CUDA runtime.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
root=runs/meta-gru-2026-12-27
mkdir -p "$root/logs"
.venv/bin/python -m pytest tests/test_transition_fit.py tests/test_transition_state.py tests/test_architecture_models.py tests/test_meta_methods.py tests/test_meta_collect.py
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m scripts.transition_preflight "$root" "$i" >"$root/logs/pre$i.log" 2>&1
done
```

Inspect both profiles and exact restoration and sibling checks. Pass the published lock digest in EXPECTED. The four workers each run one seed per rate and schedule.

```bash
bash scripts/meta_stage.sh "$root" "${EXPECTED:?provide the external lock SHA256}" >"$root/logs/targets.log" 2>&1
```

Copy checkpoints as their seals and outcomes arrive. Verify the full file inventory against the pod before stopping it. Reproduce the analysis locally into an empty directory after restoring this study and the earlier inputs. The selection stage runs before the verifier reads the confirmation outcomes.

```bash
set -e
root=runs/meta-gru-2026-12-27
out=$(mktemp -d)
.venv/bin/python -m scripts.meta_results "$root" "$out" --stage select
.venv/bin/python -m scripts.verify_meta "$root" "$out"
.venv/bin/python -m scripts.meta_results "$root" "$out" --stage report
```

### Single-GPU launch

When only one A100 is available on the designated instance, run the same two profile seeds with CUDA_VISIBLE_DEVICES=0 for each. Record the physical device count. Two successful profile receipts on this host describe two checks on one device. Use `bash scripts/meta_one_gpu.sh "$root" "$EXPECTED"` in place of the two-device launcher. All four workers share GPU 0. The collection module, model, observations and scoring remain unchanged.

## Mechanism checks after scoring

The audit separately binds the exact plan, source, model, checkpoints, training records and issued forecasts. The scorer enforces the screen and confirmation split. Use both. Once the selection, audit and score files exist, the following command replays descriptive diagnostics. To reproduce the published metrics byte for byte, use the original selection.json in place of repeating the select stage. A new selection records a new timestamp and hash. The diagnostics use every rate after selection. They cannot change the chosen method.

```bash
.venv/bin/python -m scripts.meta_diagnostics "$root" "$out" "$out/diagnostics"
.venv/bin/python -m scripts.meta_figure "$out/metrics.json" > "$out/gains.svg"
```

For seven paired method families, hold loss history fixed and replace the state history with each of the other three seeds at the same rate and schedule. Average the three absolute errors for each query. Verify that loss-only forecasts never change. Compare the real state model with its loss-only counterpart and with its own mismatched state forecasts. These are different questions. A method can rely on a seed's state yet perform worse than a simpler model. Changing inputs can produce unnatural combinations. For kernel and neighbor models, adding state also redistributes the weights in the distance function.

For each method, average squared errors over seeds, schedules, rates and queries. The squared mean error of each four-seed group at a particular query plus the variance of its errors across seeds equals that group's mean squared error. Averaging both components over queries and recipes separates error common to a recipe from missed seed differences. This diagnostic uses squared error. The primary comparison continues to use absolute error. The three time windows cover steps 200–360, 400–560 and 600–800. Omit each learning rate once to check sensitivity to any single group.

## Predict from five numbers

The standalone entry point needs only the checkout and NumPy. Supply the same 1.89M GRU, AdamW and pinned validation setup, a peak learning rate in [0.00031, 0.00265], the planned schedule and five validation losses in nats per byte. The following numbers illustrate the input format. They are not a measured run.

```bash
.venv/bin/python -m scripts.forecast_gru20 --lr .001 --schedule flat --losses 5.53 3.21 3.13 3.08 3.03
```

It verifies the saved coefficients and inference code, then returns the estimated shift and 16 forecasts of validation NLL and byte perplexity alongside the reference NLL. The caller is responsible for matching the training configuration. Inputs from a different tokenizer, optimizer, architecture, dataset or budget have no validation here.
