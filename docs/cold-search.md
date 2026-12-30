# Can a short campaign repay the cost of learning a shortlist?

This is a targeted follow-up, designed **after** the original 24-book test.
The three-probe rule's five book-level losses to six early stops were all
among the eight books with the highest reuse. Evaluate a new rule only on
previously unused books and retain the older results unchanged. The claim
is specific to the 10.8M SwiGLU decoder, 60,000 training bytes and
3,276,800 scheduled training targets. The other experiments motivated
this choice. Their research cost is separate from using the new algorithm.

## What a practitioner would run

Start each campaign without a predictor. For each of two calibration books
run a broad six-candidate search. Within each candidate keep measuring
validation loss every 80 steps until two consecutive non-improvements or
1,600 updates. Ignore step zero for selection. Candidate learning rates
are 0.0002 and 0.00055 with Adam, 0.00075 and 0.0026 with AdamW at decay
0.075, and 0.00175 and 0.0031 with AdamW at decay 0.2. Adam uses 0.0001
decay. Compare the best validation loss of each candidate averaged over
the two books. Keep one Adam and one AdamW recipe, with ties favoring
the lower rate. Give each a training budget ending one measurement after
the later of its two best checkpoints, capped at the original horizon.
The rule can observe new validation losses up to that budget and deploy
the best checkpoint of either recipe. It needs no historical weights.

Run 24 new paired searches. Charge **both calibration searches plus selector
fitting** to the new rule over those 24 decisions. Compare to running
the identical broad six with patience for every work. Both deploy directly
and pay for retaining, restoring, validating and testing the winning weights.
This avoids an unnecessary second fit. Run three paired campaigns using
fresh starts and data orders, with the same books. Randomize policy order.
No sharing of model training across policies. Both calibrated policies pay
the full setup for the comparison, even though the research run fits their
common table only once per campaign. The original historical probe is for
comparison only and gets its previous training for free.

One primary question compares the calibrated pair (paired) with the broad
six (wide6). The same 24 works appear in all campaigns. Average paired
changes over seeds within each work. Conditional on the three calibration
tables, require one-sided 95% t bounds (23 degrees of freedom) below +0.005
nats per byte for the test penalty, and at most zero for seconds and training
targets minus half the reference cost. Report the zero-loss criterion too.
This single additional test has no error guarantee jointly with earlier
studies. Count validation and test targets separately. Use warm synchronized
wall time covering initialization through test. Common CUDA preflight, code
and data staging, archival work, and earlier research are outside these timers.
These are costs of executing the two workflows on an available device.

Use the same three seeds per work across diagnostic baselines. Try one
calibrated candidate at its predicted budget (single), the two extreme rates
with ordinary patience and no calibration (extremes), six 10% probes followed
by patience on the leading two (race6), and the old three-probe rule
(probe3pat). These comparisons test whether learning adds anything over
predefining a small set. Commit the design and source hashes before training.
Record each validation decision and weight hash before opening the test
split. Verify duplicate observations across policies and charge every prefix.
