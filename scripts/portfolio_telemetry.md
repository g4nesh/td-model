# Do telemetry snapshots add information beyond the loss prefix?

This is a locked secondary analysis of existing or ongoing training runs. A and B
outcomes were available during design. No C, D or E outcomes entered the design
or fit of this diagnostic. A lock after the start of collection is a replay
study, even if the inputs were collected before the remaining updates. Any
revision after outcome disclosure requires a separate, exploratory analysis.

## Replication

Restore the raw portfolio snapshot under `runs/portfolio-2026-12-27`. Use the
same project environment for all three commands. The code checks exact model
and forecast replay, so numerical differences between BLAS implementations can
require the original environment. Run from the repository root.

```sh
.venv/bin/python -m scripts.portfolio_telemetry freeze
.venv/bin/python -m scripts.portfolio_telemetry issue C D E
.venv/bin/python -m scripts.portfolio_telemetry score C D E
```

Freeze reads only A and B. It records the protocol, source digests, per-file
prefix hashes, extracted inputs and coefficients in
`reports/portfolio-2026-12-27/telemetry/frozen.json`. The two training gate and
trajectory digests are pinned in source. Each later invocation reproduces the
lock. Issue reads only the held-out plan, gate, issue, fit digest and prefix
records for the requested series, emitting `LETTER-issued.json`. For a partial
transfer, add `--raw-root PATH` pointing to the parent of the held-out folders.
Score requires the prior issuance and audited trajectories, verifies numerical
replay before opening the outcomes, and writes `LETTER-scores.json`. Issue and
score allow individual letters. Save the printed digests and commit the lock
and forecasts before inspecting scores. Existing differing outputs are refused.

## Design

Fit on 256 runs in 64 matched four-rate menus from A and B only. The single
target is final validation cross-entropy in nats per byte. Test text, future
telemetry and suffix curves supply no predictors or fitting targets. Evaluate
each held-out series separately. C changes architectures, D changes text,
horizon and exposure, and E shifts the rate grid with paired seeds. Menus can
share texts, recipes and seeds. These are descriptive transfer comparisons.

All arms fit one ridge to individual run endpoints using the same training
rows. Z-score columns with A/B population moments and a standard deviation
floor of 1e-8. Minimize summed squared residuals plus alpha times squared
coefficient norm with a free intercept. Clip evaluation z-scores to ±4 and
predictions below zero to zero. Use alpha 8 for the primary comparison and
64 as a fixed sensitivity analysis. No selection or adaptation on C–E.

* **metadata** uses log peak rate, size, steps and exposure relative to
  0.0026, 400,000 parameters, 3,200 updates and ten nominal passes. Include
  squared log rate and its products with the other three logs. One nominal
  pass covers as many 512-target updates as training bytes divided by 512.
* **probe** adds validation level at 20%, validation drops from 5–10%,
  10–20% and 15–20%, validation minus fixed training-probe gap at 20%, gap
  change since 10% and training-probe drop from 5–20%. Scale differences by
  the larger of the 20% validation level and 0.1.
* **relative** also adds the seven probe features centered within each
  four-rate menu. All four observed prefixes are available at the decision.
* **gradient**, **weight** and **batch** each augment relative with one
  telemetry channel. **norms** adds both norms and **all** adds all three.
  For each channel use the mean, population standard deviation and last-two
  minus first-two mean over 5%, 10%, 15% and 20%. The channels are log global
  gradient norm before clipping, log post-update weight norm divided by the
  square root of parameter count inside the logarithm, and single minibatch
  loss minus the corresponding training probe. Floor norms at 1e-8. These
  four snapshots per run give sparse measurements of optimization state.

## Interpretation

The primary contrast is **all_8 minus relative_8** on endpoint mean absolute
error. Negative favors additional telemetry. Report the two-completion regret
contrast separately. A gain in forecasting precision supports shortlisting
only if regret also falls. Require both contrasts to be negative in every
series for a consistent joint advantage. The other comparisons are diagnostic.

Score endpoint error and the error after subtracting each menu's mean from
its predicted and observed losses separately. Sort predictions ascending,
breaking ties by lower peak rate. Finish one or two, deploy the best observed
validation finisher and report its excess over the four-rate minimum plus the
count of menus retaining that minimum. Compare each model to relative at the
same penalty with paired per-menu differences and lower/equal/higher counts.
Screening all four to 20% costs 40% or 60% of exhaustive training targets.
Metadata alone could instead skip prefixes and spend 25% or 50%. All suffixes
were needed for scoring. No accelerator-time savings are measured here.
