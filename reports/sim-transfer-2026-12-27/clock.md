# Exploratory learning-speed model

The frozen adaptive rule hit its maximum allowed positive shift on all 24 prefixes. The ensemble and current-loss screen also selected the identical unordered pair in every panel. These are properties of the predictions alone.

I added this analysis after seeing those predictions, while the GPU continuations were running. The code reads the sealed input and the same historical training curves. No target suffix file is needed to generate any of these forecasts. This analysis is separate from the precommitted models.

## Estimate two effects of a changing learning rate

A schedule can slow forward progress and change final loss through annealing. [Scaling Law with Learning Rate Annealing](https://arxiv.org/abs/2408.11029) motivates distinguishing those effects. This implementation uses its own matched-pair estimator and a simple instantaneous decay term.

1. Define progress at step s as the sum of the relative learning rates raised to power p through s. Try p of 0, 0.5 and 1. The main exploratory choice is 0.5. At p of 0 only the elapsed step count matters.
2. Use 56 historical flat/cosine pairs matched by architecture, horizon, peak LR and seed. For each scheduled curve interpolate the flat loss at equal progress. Subtract the difference already present at the 20% cutoff. Divide the late gap by the change in relative LR since cutoff, and take the median over the 60–100% grid. Fit a robust line to this coefficient against log peak rate using the median pairwise slope.
3. For one new run, remove the estimated LR effect from the 10%, 15% and 20% losses. Fit a nonnegative amplitude for a power law in progress anchored to the measured 20% loss, with exponent fixed at 0.4. Project all 16 points, restoring the scheduled LR effect. A separate speed-only control uses raw step count and no LR effect.
4. A schedule-restricted control simply retains the best two current losses within each schedule. This measures whether the shortlist is largely explained by preferring one schedule.

The model uses global rate coefficients and has no guarantee of transfer across the change in architecture or horizon. It is deliberately small enough to expose where the timing assumption fails.

## Step-matched decision control

I added a secondary staged replay while the GPU was training, before downloading suffixes. Compare the two-of-six policy with the following allocation. Run all six to 20%, rank by a specified forecast or current loss, advance the top three to 60%, then complete the one with the lowest measured loss at 60%. The replay uses 6 × 0.20 + 3 × 0.40 + 1 × 0.40 = 2.8 full-run equivalents per panel, identical to completing two after observing all six prefixes. This is a fixed successive-halving style control. It uses no measurements from a candidate after its simulated rejection. The complete runs supply the oracle and audit labels.
