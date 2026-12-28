# Does protecting a slow rate help when a training set is small?

This is the follow-up to [the eight-book search](agent-search.md). The primary
predictor is the previously evaluated `reversal_split`. The designated challenger
is `split_low_reuse`. All other variants are exploratory. Freeze the plan and
the earlier history before collection. Prior outcomes motivated the hypothesis,
so only new works enter this comparison.

## Design

Use six [new works](../catalog/exposure-text-20261228/sources.json), one each in
English, French, Spanish, Chinese, German and Portuguese. Train on nested 60,000,
180,000 and 540,000 byte prefixes of each training split. Hold the validation and
test regions fixed. There are 54.61, 18.20 and 6.07 planned byte targets per
training byte respectively. Sampling is with replacement. Content and available
data change alongside reuse. This cannot identify a pure causal effect of reuse.

Use two search seeds per work, 898000 + twice the zero-based book index + the
replicate index. Add 1,000 for deployment. Pair seeds across prefix sizes.
GPU 0 takes the first replicate of each work and GPU 1 the second. This pairs
device effects within each comparison but confounds device and replicate.
Across rates in a cell, match initialization, batch stream, probes and schedule.
Across sizes the batch offsets differ. Use the original 24 rates and shuffle
the collection order. The 1,825,280-parameter causal mixer trains 6,400 updates
of 512 byte targets, context 64, cosine schedule and AdamW weight decay 0.075.
Log at 0, 5, 10, 15, 20, 30 and 100 percent. All 864 trajectories support
a shared replay. Only measurements a policy pays for enter its decisions.

## Decisions and costs

Retain the 21 earlier strategies. Qwen3-32B proposes four distinct untried rates
per round. Its own ranking uses four rotations. Keep the same menu permutation
seed within a work and the same initial proposal across agent policies in a cell.
Qwen receives the training size but no internal replicate identifier. Compare
split against Qwen ranking, Qwen finishing all, and the agent-free fixed grid
of twelve even-indexed rates. The split rule ranks frozen forecasts of training
loss plus generalization gap at 20 percent. Complete its two best prospects.
Select the completed finalist with minimum validation loss across funded rounds.

Add eleven [fixed variants](../scripts/exposure_select.py). The designated
challenger keeps the split winner and reserves a slot for the slowest proposal
at 32 or more targets per training byte (only 60k). If already kept, use split's
runner-up. Contrast an unconditional reserve, the same gate on early validation,
four gap weights, two Qwen rank blends, a retrieval blend and a gap-growth guard.
No fitting, thresholds or policy selection using new outcomes.

Each policy gets at most 39,321,600 training targets and 600 warm single-A100
seconds per cell. Charge only whole funded rounds, including model input and
generation time even on cache hits, numerical ranking, measured trajectory
segments, probes and profiled checkpoint overhead. Report unused allowances.
Reserve a separate 75 seconds for one full fresh-seed deployment and test.
Freeze and replay every choice before opening test outcomes. Deduplicate identical
deployments within cell but charge each policy separately. Report violations
instead of silently dropping runs. Multiply replay seconds by 4.39/7200 USD.
Separately account for shared physical work, startup and the elapsed pod window.
Replay estimates exclude provisioning and archival overhead.

## Interpretation

Report test nats per byte, Qwen tokens, training targets and estimated costs.
Average seed differences within books, then weight books equally. Compare
split minus each control within size and pooled, and the change in that
difference from light to heavy reuse. Compare the designated challenger
against split at 60k. Smaller differences favor the first method. Include
20,000 paired book bootstrap draws, book-level outcomes and leave-one-book-out
sensitivity. Six independent works limit precision. Repeats, arms and
overlapping search trajectories do not increase the independent sample size.
The other comparisons lack multiplicity correction. No universal search,
frontier-scale transfer or realized savings claim follows from this pilot.
