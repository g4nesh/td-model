# Can a search controller cut the total cost of tuning a Transformer in half?

## Development plan, 30 December 2026 UTC

This is a study of repeated tuning with a known menu. The target is the cost
of a **search and one new fit scored on a reserved test segment**. A decision
based on early observations can be useful even if it cannot forecast the full
training trajectory. This pilot has no language model in the controller.

Use 36 new English-language works by different authors. Separate 12 development
works from 24 confirmation works, half fiction within each. Inspect the
[hash and source catalog](../catalog/overnight-text-20261230/sources.json).
All are Project Gutenberg texts, as in the earlier study. An overlap audit
checked exact 128-byte matches across the new splits and against 177 previous
splits. This cannot establish independence from every prior training source.

Cross two new causal decoders with two twelve-configuration menus on every work.
One uses learned positions, LayerNorm and GELU with width 256 and four blocks.
The other uses rotary positions, RMSNorm and SwiGLU with width 384 and six
blocks. Architecture, size and initialization differ together. Each candidate
uses a shared within-search seed and draws 32 windows of 64 target bytes per
step for 1,600 steps. Evaluate the same 128 train and 128 validation windows
at initialization and each 5% progress boundary. Use fixed Adam or AdamW,
5% linear warmup and cosine decay to 10% of peak. Randomize quartet order by
context. Compare a rate-only menu at AdamW decay .075 with a menu where
each rate quartet has its own optimizer and decay. Thus the latter tests
selection across bundles, without identifying a causal optimizer effect.

**Freeze the adaptive comparator before collecting development data.** Use
the historical regression (SHA256
`97c22b0a079af54870f85db1730e04ee19a4cb4c6acba40cc8be6f7075dce09d`).
At 32 or more sampled targets per training byte use the lower two rates of
each quartet, otherwise use the middle two. Pick one per quartet by predicted
loss difference. Start with two predictions, dropping the worst on comparable
bundles and the third on incomparable ones. If the better endpoint rises
more than 0.05 nats per byte above its second-half minimum, complete the four
remaining members of the six-fit rule. Always choose by final validation loss.

Development runs every configuration to completion without test scoring.
Leave one work out at a time, including all its contexts, when developing
history-based selectors. Freeze the trained selector, decision rules and
live confirmation plan before any confirmation fits. Lock choices before
opening test outcomes. Report the paired change in test loss, the time and
target ratios against both six-fit reuse and GP expected improvement, and
a separate comparison with the fixed grid. Require a one-sided bound below
+0.005 nats per byte as in the preceding study and report evidence at zero
separately. Resample or average at work level. Include all attempts and
account separately for the one-time cost of developing the selectors.

## Confirmation plan, specified during development

Early development curves showed large reversals in the larger model. This
motivated an additional use case before we opened the confirmation works.
The two questions are different.

1. **Fixed endpoint.** Each controller selects a recipe for exactly 1,600
   updates. Require success against both six-fit reuse and six-fit GP-EI.
2. **Joint choice of recipe and duration.** Preserve the original schedule
   and learn which checkpoint to target on a fresh initialization. Require
   success against both full-fit references and against a six-candidate
   patience rule. The latter uses exactly the reuse pool, observes each
   candidate every 5%, stops it after two consecutive non-improvements
   after its running best, and chooses the best validation checkpoint
   across all six trials. It also pays for retraining only to that point.

For each question and each of the two menus, pick **one** candidate on
development data. Use leave-one-work-out mean chosen validation loss plus
half the standard error of regret to the 12-candidate oracle (to the best
grid point for the joint question). Exclude comparisons and the frozen
adaptive rule. From that ranking take the first candidate whose development
time estimate is at most 49% of the faster full reference for question 1,
or 49% of patience search for question 2. The estimate uses actual prefix
times plus a replay of the chosen training duration for deployment. This
screen does not use test data and makes no guarantee about confirmation time.
Save both model states, all out-of-fold decisions, the time screen and every
method name before launching searches. The unrestricted winners, additional
probes, grid, two-fit plan, original 0.05 adaptive policy, cheap no-probe
portfolios and random promotions are diagnostics unless selected above.

Run 96 paired contexts across 24 new works, two models and two menus.
Rotate the three sizes by work. Each context gets a different search seed,
shared across candidates and controllers. Balance both GPU assignments for
each architecture and menu. Randomize policy order. Within one GPU run
one policy at a time, with **no reuse of fitted candidates between searches**.
Each call gets only train and validation arrays through the purchased step.
Paused candidates resume in memory. Account for every discarded prefix,
including steps past the checkpoint selected by a patience policy. The
direct historical default spends zero search targets.

Before scoring any test outcome, hash the search records and lock all
choices. For every distinct choice of work, model, menu, recipe and horizon,
execute three new training runs with seeds offset by 1, 2 and 3. Identical
decisions share these exact evaluations. Score every complete 64-target
test window starting from byte zero with stride 64. Count the mean cost
of one fresh deployment for every policy, even if its choice was shared.
This is the expected cost of a single decision. Also report the actual
research work including all repetitions, development and monitoring.

Measure synchronized warm device wall time from loading the split through
model creation, graph capture, all probes, decisions and cleanup, plus
fresh training and testing. Exclude one-time data preparation, historical
training, preflight, model fitting for the controller, audit, logging and
archival checkpoint IO from warm cost. State their implications separately.
Report time and actual training targets, including a count of evaluation
targets separately. Each target is one next-byte prediction. No token API
is used. The cost allocation is USD 4.39 per 7,200 device seconds when both
devices are occupied. It is distinct from the provider bill.

Average paired outcomes within each work first. The four primary tests use
one-sided t bounds at 98.75% (Bonferroni across four claims, 23 degrees of
freedom, critical value 2.397875064657099). Within each claim **every**
reference must meet all three gates. Require an upper bound below 0.005
for the mean test-loss penalty, and upper bounds at most zero for both
candidate seconds minus half baseline seconds and candidate training targets
minus half baseline targets. Also show raw changes, ordinary 95% intervals,
a whole-work bootstrap sensitivity check and whether zero degradation is
supported. These tests assume independent work-level differences and
reasonable t approximation. An upper bound below 0.005 still permits a
small loss increase. A claim here concerns this sampling frame and these
models. It does not certify arbitrary future runs.

The initial upload used revision 6490f06. The confirmation revision adds a
test method for a precommitted duration, without changing training. Stop
on any invalid trajectory or mismatch. Preserve failures and resume complete
records without excluding hard examples. Keep the receipt for every fit
and one complete example checkpoint, reloaded and scored again on the GPU.
