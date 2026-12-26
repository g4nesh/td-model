# Fixed-prefix trajectory and state pilot

Exploratory development on newly measured WikiText-2 runs. This extends the
[forecasting plan](forecasting-experiment-plan.md) with a denser evaluation
grid and controlled measurement of internal state. It does not freeze the
full study. Use the pinned November 20 text files (Salesforce/wikitext
b08601e04326c79dfdd32d625aee71d232d685c3). Never open the text test split.

## Design before collection

* One byte-level causal transformer (64 wide, 2 layers, 4 heads, context
  64, dropout 0.1), batch 8, AdamW, FP32. The same 2,048 fixed validation
  byte targets are monitored throughout. This measures continuation of a
  monitored validation loss, not generalization to a fresh metric.
* Six learning rates × four decays define 24 groups. Each includes two
  lengths (200 and 400), two independent initializations per length and
  two schedules per initialization. Each schedule pair has the same seed,
  training data order and linear warmup to 5%, then either constant rate
  or cosine decay to 10% of peak. Confirm the schedule pairs actually have
  identical observed inputs. 192 runs do not constitute 192 independent
  recipe families. Two separate 400-step instrumented profiles are excluded.
* One forecast uses losses at 0%, 1%, 2.5% and 5%, recipe, length and
  known schedule. All 19 remaining measurements (10% through 100%, every
  five points) are scored together. There is no online correction. Labels
  come from completed runs for retrospective cross-fitting.
* Split sorted recipe IDs modulo four. All variants of a given rate/decay
  stay together, with the other three decays for that rate seen in training.
  This deliberately gives a strong baseline access to other runs at the
  same rate, length and schedule. Report its mean prediction alongside
  the neural time, cumulative LR and learned monotone LR warp controls.
  Also inspect the separate 200 to 400 and flat to cosine stress tests.
* Compare the same progress predictor with scalar inputs, with token loss
  summaries, with gradients and Adam moments, and with both. Exchange the
  two held seeds' state only at inference. Evaluate paired seed differences
  against a zero-difference prediction. This tests incremental predictive
  information. It cannot establish a causal mechanism.
* Prioritize mean absolute error across the entire remaining validation grid
  and inspect endpoint MAE separately, both in nats per byte. Show literal
  relative byte-perplexity errors and all-points hits, per-recipe differences
  and descriptive uncertainty. Report failures and timings. No model or
  epoch selection from scored outcomes. These are small, short, related
  runs with no evidence about unseen architectures or large model training.

## Run on the provider image

Use an isolated project directory with the container's CUDA runtime. Set
`R` to a fresh output directory. Keep logs per device and preserve interrupted
attempts. Stop if verification fails or the two profiles show a mismatch in
their shared history. Inspect timing and the two suffixes before the panel.

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-build-isolation -e '.[train,test]'
R=runs/trajectory-gpu-2026-12-26
.venv/bin/python scripts/trajectory_plan.py "$R"
mkdir -p "$R/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for i in 0 1
do
  CUDA_VISIBLE_DEVICES=$i .venv/bin/python -c 'from tdmodel.branching import verify_restoration; print(verify_restoration({"device":"cuda"}))' || exit 1
  CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m tdmodel.trajectory_collect \
    --plan "$R/profile.json" --data data/gpu-poc-text-20261120 \
    --device cuda --shard "$i" --shards 2 --output "$R/profile" --verify || exit 1
done
```

After reviewing the profiles, run the following once for each device index
`i` in parallel and check both exit codes.

```sh
CUDA_VISIBLE_DEVICES=$i .venv/bin/python -u -m tdmodel.trajectory_collect \
  --plan "$R/plan.json" --data data/gpu-poc-text-20261120 \
  --device cuda --shard "$i" --shards 2 --output "$R/panel" > "$R/logs/panel$i.log" 2>&1
```
