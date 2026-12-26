# One forecast after 50 updates

This is an exploratory reuse of exposed November 20 WikiText-2 outcomes. The
original intervention study and its split stay intact. The new question is
whether a completed smaller run helps forecast the **absolute validation
loss** of a larger run in this specific sweep. The recipe grid and historical
outcomes have already been inspected. This document records the choices before
fitting this replay. It cannot make historical outcomes prospectively blind.

## Population and inputs

Use the immutable [source snapshot](https://github.com/g4nesh/td-model/releases/tag/forecasting-baselines-2026-11-22)
and the [original study](../gpu-2026-11-20/README.md). Verify the plan and
records against the snapshot. Keep only original-RNG unchanged controls. Verify
that continuations from updates 300 and 600 agree on the entire trajectory and
the step-50 measurements, then count each parent once. Expect 4 learning rates
× 3 weight decays × 2 seeds × 2 sizes. Fail on an incomplete grid or a bad pair.

Predict the 3,356,160-parameter model's validation cross-entropy in nats per
byte at updates 100, 250, 500, 750 and 1,000 simultaneously. Only update 50
of the target is visible to history-aware methods. A paired anchor supplies
the 891,648-parameter model's validation loss at 50 and the five future query
positions. Both sizes use the same byte data, schedule and seed within a pair.
Availability of a completed small run is an explicit assumption at prediction
time. Reusing that curve has a different cost from training it from scratch.

## Comparisons

Hold out both seeds and both sizes for one learning-rate/weight-decay
combination at a time. Only the allowed small-run context and early larger-run
observations of held-out examples can enter prediction. Repeat as a stress
test holding out one entire learning rate at a time. The large size is seen
during fitting in both panels. These 12 combinations and four rates are a
fixed grid, not independent samples from a wider population.

Use the same multi-output ridge regression with a free intercept and unit
penalty on training-standardized features throughout. No tuning. Recipe
features are log2(LR / 0.0006), its square and log10(WD / 0.1). Compare

- recipe alone, then add step-50 validation loss, then separately add step-50
  batch loss, gradient norm and weight norm to that early forecast
- direct prediction with the small curve and recipe, with and without the
  target's step-50 loss
- prediction of the large-minus-small difference with the exact same inputs
  as direct prediction with both curves. Add the small curve back for scoring.
  Repeat direct and difference models with the other small seed of the same
  recipe throughout, to probe seed specificity
- copying the small curve, shifting by the training fold's average scale gap,
  and a recipe lookup that averages large runs at the same LR. For unseen LR,
  interpolate or extrapolate the two nearest training rate means in log LR.
  Include the overall large-run training mean.

Primary descriptive comparison is endpoint MAE for the difference versus
direct predictor given identical context. Check each against the cheap recipe
lookup and the predictor without the anchor. Report the 12 paired recipe
effects, errors by held-out rate, endpoint RMSE and tail, mean five-query
error, and coverage at 0.005, 0.01, 0.02 and 0.05 nats/byte. Also measure the
absolute gap between repeat outcomes as a reference for scale. It is not a
noise floor. No thresholds here confer statistical significance. A novel
method claim would require additional controls and a new prospective study.

Use CPU only with a 60-second cooperative limit for this small fixed matrix,
including input verification. Save every prediction, fold coefficient and
split along with separate truths, code/input hashes, runtime and status.
No new LM training or GPU allocation. Report previous parent training and
evaluation costs separately from analysis time.
