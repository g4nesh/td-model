# Prospective architecture and size transfer

Use the prior study's frozen 64-wide, two-layer Transformer model. Ask how well it predicts unseen GRUs and larger models without any target calibration outcomes. Separately measure the value of completing one or three reference runs per schedule and architecture-size combination. This is an exploratory development study.

* Match a 136,960 parameter Transformer with a 136,416 parameter GRU and a 1,890,432 parameter Transformer with a 1,894,320 parameter GRU. Widths are 64, 87, 192 and 270 respectively. Small models have two layers, large models four. GRU uses a fused recurrent stack and .1 pre-head dropout. The baseline Transformer keeps its original positional embeddings, layer normalization and dropout. A change in model family includes these design differences.
* Keep training and validation text bytes, byte tokenizer, schedule, 512 training byte targets per update, 2,048 fixed validation targets per query, AdamW settings and clipping fixed. Use four target peak learning rates (.00042, .00068, .00135, .0021), .075 weight decay, two initially matched seeds, flat or cosine decay. All four cells share the data-order seeds. There are 64 targets but only four rate groups. The 800-step comparison measures the trained recipe, without architecture-specific optimizer tuning.
* Exclude four 200-step verification profiles from every fit and decision. Use the 40 historical flat/cosine 800-step small Transformer runs for new source-only methods. The previous frozen methods use the saved pilot bundle. Calibration runs use peak rates .0003, .0009, .0027, with matched flat and cosine starts. No target seed or target learning rate is used for calibration. Calibration labels may only enter methods beginning with donor_. Compare the direct donor interpolation with cheaper and prefix-based alternatives.
* At step 40 freeze one prediction of all 19 future validation losses, from four early measurements at steps 0, 8, 20, 40 and the recipe. Forecasts do not see other target runs. Save the model, predeclared contrasts, predictions and SHA256 receipt independently of the training machines before resuming. Never select evaluation runs or update the forecast using the suffix.
* Primary comparison is the original blend versus cumulative-LR anchor on trajectory MAE within each cell. Compare the three-reference donor curve against the unadapted blend separately. Show endpoint and every-query 5% relative byte-perplexity hits. All other methods and schedule breakdowns are diagnostic. Treat the 1.89M GRU as the joint transfer challenge. No claims about billion-parameter extrapolation, unseen data or savings follow from this panel.

## Replay the completed panel without a GPU

See the [December 26 findings](../reports/architecture-study-2026-12-26/README.md).
The [offline explorer](../reports/architecture-study-2026-12-26/replay.html)
contains all measured targets and forecasts and works without the checkpoints.
For the full audit, follow [local handoff](local-handoff.md) to restore the
entire chain. Run from the repository root at the study revision with the
project virtual environment active. The audit binds source hashes and checks
the historical and original preflight directories alongside the corrected run.
Use a fresh output directory.

```sh
set -e
root=runs/architecture-study-2026-12-26
history=runs/horizon-pilot-2026-12-26
report=reports/architecture-study-2026-12-26
out=$(mktemp -d)
shasum -a 256 -c "$report/pod-files.sha256" > "$out/file-checks.log"
python scripts/verify_architecture_study.py "$root" > "$out/collection-audit.json"
python -m tdmodel.architecture_issue "$root" "$history" --replay
python -m scripts.architecture_results "$root" "$out"
python -m scripts.compose_transfer "$root" --score "$out/composition.json"
python -m scripts.architecture_pairs "$root" "$out"
for file in metrics.json composition.json methods.csv seed-pairs.json
do
  cmp "$out/$file" "$report/$file"
done
```

The two audit files include paths or elapsed times. The HTML embeds its
audit. Expect those bytes to differ on replay. Use the same numerical
environment for byte comparisons. The model replay allows numerical drift
below 1e-9. The post-hoc seed-pair analysis reports rankings at later
cutoffs using actual observations. It does not revise any saved forecast.

## Repeat the design on authorized GPUs

The original pod is stopped. The following is a new collection recipe.
Use a fresh directory in a verified two-GPU container, the project virtual
environment, pinned text in `data/gpu-poc-text-20261120`, and the historical
predictor and 800-step records. Preserve the source revision, environment,
per-device CUDA restoration receipts and worker logs. A rerun of this
fixed plan repeats the same target seeds and rates. Use a new registered
plan and new holdouts for a scientific replication.

```bash
set -euo pipefail
root=$(mktemp -d runs/architecture-repeat.XXXXXXXX)
history=runs/horizon-pilot-2026-12-26
mkdir "$root/logs"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for gpu in 0 1
do
  for module in branching architecture_models
  do
    CUDA_VISIBLE_DEVICES=$gpu python -c "import json
from tdmodel.$module import verify_restoration
print(json.dumps(verify_restoration({'device': 'cuda', 'verification_atol': 0.0})))" \
      > "$root/logs/$module-$gpu.json"
  done
done
python -m tdmodel.architecture_collect "$root" init
collect_stage() {
  local stage=$1 worker pid failed=0
  local -a pids=()
  for worker in 0 1 2 3
  do
    CUDA_VISIBLE_DEVICES=$((worker % 2)) python -m tdmodel.architecture_collect \
      "$root" "$stage" --workers 4 --worker "$worker" \
      > "$root/logs/$stage-$worker.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}
collect_stage profile
```

Inspect the four verification profiles and their unchanged replay and sibling
checks before continuing. Each profile is 200 steps and stays outside fitting.
The original workers started their own prefix stages as calibration finished.
The recipe below uses a barrier to simplify supervision.

```bash
collect_stage calibration
collect_stage prefix
python -m tdmodel.architecture_issue "$root" "$history"
python -m tdmodel.architecture_issue "$root" "$history" --replay
```

Save and verify the full forecast bundle away from the training host and
commit the lock and manifest before continuing. Set up copying during the
run and watch completion so the GPUs can stop promptly. Preserve every
attempt, including errors. Do not run reporting or publication on idle GPUs.

```bash
collect_stage outcomes
```

Copy all artifacts off the host and compare SHA256 manifests before stopping
a host with ephemeral storage. Score using the new root and a fresh report
directory. The full provenance auditor above targets the original two-folder
receipt layout. Bind it to the new paths and plan for a new collection.
