# Does a shortlist calibrated on averaged weights halve optimizer search cost?

Freeze the prospective extension of the December 30 validation replay before any new calibration.
The ranker is fixed, its six scores are estimated anew for each model and seed on two calibration
books, and then the table is locked before any training on the 24 other authors. Each learned
method pays for both full calibration searches plus fitting over 24 jobs. No previous curves are
used in fitting. Static alternatives were chosen using the earlier studies.

## Design

* Use 26 new English Project Gutenberg books. Only the first 180,000 training bytes per book
  are used. The last split stays hidden for selection. Use eight-block SwiGLU with width 640
  and ten-block GELU with width 768. Each gets two seeds per work. One worker per GPU,
  alternating assignment. Same initialization and sample sequence within a comparison.
  Each arm trains independently in seeded random order, with no cross-policy reuse.
* Retain the 1,600-step schedule, batch of 32 by 64 bytes and six-recipe menu. Adam with
  decay 0.0001 uses rates 0.0002 and 0.00055. AdamW with decay 0.075 uses 0.00075 and
  0.0026. AdamW with decay 0.2 uses 0.00175 and 0.0031.
* Every 80 updates evaluate raw weights and, when available, the uniform means of the last
  two and last three checkpoints of that recipe. Restore raw weights before advancing.
  Always stop at two consecutive misses of the best raw validation loss or the budget,
  whichever comes first. Exclude step zero. Deploy the lowest validation loss observed
  over all paid weights, breaking ties by menu position, step, then shorter window.
  Lock the selected weights' digest before reading test losses. No retraining.
* Require zero-tolerance CUDA preflight on both GPUs for both backbones and optimizers.
  Verify all common observed curves, winner digests, evaluation costs and paired timing.
  Keep failed receipts. Any failed attempts require explicit accounting before cost claims.

## Locked comparisons

The primary arm, matched2, is the two-recipe algorithm from scripts/average_replay.py.
Rank the six recipes by the mean of their best validation losses among raw and averaged
weights on both calibration books. Break ties by lower learning rate. Run the best two.
Both required references also average checkpoints. fixed2 uses the earlier fixed extremes
0.0002 and 0.0031. wide6 uses all six.

Other arms are diagnostic and cannot replace the primary after inspection.

* matched1 runs only the first ranked recipe.
* capped1 and capped2 also cap each selected recipe at one check after the later of its two
  best calibration checkpoints, subject to the original maximum.
* raw2 uses the same paid calibration data but ranks on raw checkpoints alone.
* prior1 runs 0.00175. prior2 adds 0.0031. These are strong fixed alternatives from the earlier
  averaged-checkpoint winners. early1 also limits 0.00175 to half the schedule.

## Measurement

The unit is an author. Average the two paired seed differences within each work separately
for each model. One-sided paired t bounds at 95% over 24 works are conditional on the calibration.
To claim 50% savings without a mean loss increase, require upper bounds at most zero on
candidate minus half the reference for both synchronized device seconds and training targets,
and at most zero on the test-loss change in nats per byte. Report the earlier, weaker
noninferiority convention of an upper bound below +0.005 separately. The primary joint
claim requires passing all four model and reference combinations. Single contrasts, pooled
summaries and variants are descriptive. Report evaluation targets separately and check the
combined target count. A mean bound does not guarantee individual decisions.

Time on the ready GPU includes data loading for trials, training, discarded prefixes, scoring
averages, selection, weight retention and restoration, hashing and test evaluation. Report full
study-window rental separately. Shared environment installation, preflight, corpus construction,
audit and archival work and earlier research are outside the per-job estimates. No LLM inference
is involved. These are new models and texts within the byte-level tuning setting.
