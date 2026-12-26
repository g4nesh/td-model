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

## Fit and verify

```sh
bash scripts/fit_trajectory_pilot.sh "$R"
.venv/bin/python -m tdmodel.trajectory_panel "$R"
.venv/bin/python scripts/render_trajectory_pilot.py --plan "$R/plan.json" \
  --input "$R/inputs" --predictions "$R/forecast/predictions.jsonl" --output "$R/replay.html"
```

The launcher verifies plan, code, train/validation and checkpoint hashes,
matching schedule histories, successful profiles and all expected files. It
creates a separate directory containing only the planned fields, scalar
prefix, 60 state summaries and future label vector. Only the training folds'
labels enter fitting. The scoring process can see held outcomes. This is a
retrospective experiment.

* GPU 0 runs the primary four-fold comparison. GPU 1 fits a paired diagnostic
  and two transfer panels. Both require CUDA. Scoring and audit use CPU.
  Each neural method uses three initializations (17, 29, 43), 400 full-batch
  Adam steps, LR .003, weight decay .0001, gradient clipping at 5. Average
  the three predictions per run. No early stopping or calibration on targets.
* Use a two-layer width-32 tanh encoder. The shared decoder sees the encoded
  features, five gate values and one progress scalar. Controls use remaining
  time fraction or cumulative fraction of the remaining LR sum. The learned
  version takes a softmax-weighted mean of powers 0.5, 0.75, 1, 1.5 and 2.5
  of that LR coordinate. All end at one. Only the joint fit can change how
  the endpoint maps to loss. Equal parameter counts allow different numbers
  of active inputs. Monotonicity applies to the clock, not the predicted loss.
* Every normalization is learned on training rows. Columns with standard
  deviation below 1e-10 are suppressed at fit and inference. In the transfer
  panels, use other recipes at the source level only, e.g. fit flat schedules
  on 18 recipes and score cosine on six disjoint recipes. The analytic clock
  still sees the planned schedule. With only one duration in training, the
  neural head has no learned duration coefficient. These are stress tests of
  one extrapolation, not evidence of universal transfer.
* A separate diagnostic sees both early prefixes for a matched pair. Fit
  signed loss differences (higher numeric seed minus lower) directly with
  no-intercept ridge on signed input differences. Scale by training RMS and
  square root of block width. Use a penalty of 0.1 times the number of
  training pairs. Compare against predicting zero difference. An extra
  loss mean duplicates the scalar cutoff, so omit it in this diagnostic.
  This uses two histories and cannot substitute for the single-run forecast.
* Report 4,000-draw recipe bootstrap intervals conditional on fitted folds.
  The fixed grid and overlapping training sets limit interpretation. The
  launcher checks recorded fit splits, ensemble reconstruction, model hashes,
  lookup composition, monotone clocks and direction of held-seed swaps in a
  separate audit. The generic metrics evaluator by itself does not certify
  these. No measured compute savings are implied by an accurate forecast.

To audit the fitted models on the original GPU image, use the saved weights
from a trusted collection. Run this once after the fitting script.

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.replay_trajectory_weights "$R"
```

The replay rebuilds transforms from the training fold. It strips the held
runs' future vectors before passing the inputs to each loaded predictor
and compares predictions, progress and gates to the saved values. The
audit wrapper has access to outcomes for verification. This is an
inference check, not a prospective blind trial.

The exploratory breakdown by horizon can be recreated using the command
below. It was added after inspecting the paired diagnostic. Its 19 intervals
are descriptive and unadjusted for examining multiple queries.

```sh
.venv/bin/python -m scripts.trajectory_gap_profile "$R/gaps" "$R/gap-by-horizon.csv"
```

## Follow-up after seeing the primary errors

This exploratory follow-up reuses the same 192 runs and four held-recipe
folds. Its primary comparison is against the unmodified historical mean.
Use the original pilot directory as `R`. The two runs that share a prefix
always stay together.

```sh
S=runs/trajectory-residual-2026-12-26
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m tdmodel.trajectory_residual "$R" "$S" --device cuda
.venv/bin/python scripts/verify_trajectory_residual.py "$R" "$S"
```

For every training row, take four references at the same peak rate, duration
and schedule from the other two training decays. For each held row take six
references from all three training decays. Subtract the reference mean from
the early features and, during training only, from the 19 future losses.
Fit a separate linear correction at each horizon using no-intercept ridge,
with the same fixed penalty per row and RMS block scaling as the seed-gap
diagnostic. Add these corrections to the held row's historical reference
curve. Exclude the redundant token-loss mean. A separate NumPy check verifies
the donor sets, model equations, reference predictions and every corrected
prediction. The scorer and verifier see the held labels for evaluation.
