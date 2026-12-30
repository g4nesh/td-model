# A harder baseline for the three-probe policy

Decided after development and the start of the smaller searches, before
opening their confirmation losses. This separate, secondary transfer test
uses the **same 24 confirmation books**, with new training seeds and a
larger 25,960,960-parameter decoder (eight blocks, width 512, SwiGLU).
It adds no independent authors. The 10.8M SwiGLU development table supplies
the historical priors without refitting. Keep the 12-configuration optimizer
menu, reuse strata, 1,600-step schedule, 64-byte context, batch of 32 and
validation probe from the [original design](overnight-search.md). Use three
independent paired searches per work. The sample size for inference is 24.

**Question.** Can a controller cut total time and training targets in half
if all competitors can early stop and deploy their best weights immediately?
Each policy pays for its own setup, training, evaluations, saving the best
weights in memory, restoring those weights, verifying their validation loss,
scoring test windows and cleanup. There is no second training run. Include
the decision lock and weight fingerprint before each test in the timer.
Record research overhead and the development budget separately.

Run the following six searches per context in a seeded random order.
All use the best validation measurement purchased at any 5% boundary
excluding initialization. Patience stops a candidate after two consecutive
measurements without a new best or at the end of the schedule.

* **Primary, probe3pat.** Measure three historical candidates at 10%.
  Subtract the candidate's average remaining improvement from the measured
  loss, continue the projected leader with patience and keep the best
  checkpoint among all paid measurements.
* **References.** Run patience on six candidates independently. Use the
  original reuse set (patience6) and a broader set covering 0.0002, 0.00055,
  0.00075, 0.0026, 0.00175 and 0.0031 (wide6). The latter addresses the risk
  that the reuse filter drops the best high rates.
* **Diagnostics.** Run patience on one historical choice (tuned1) or on
  AdamW at 0.00075 (default1). For race6, measure all of wide6 to 10%,
  continue the two lowest validation losses with patience, retain the best
  checkpoint among all paid observations.

The primary policy must clear the same three gates against **both**
references. Average within work first. For this single secondary question
use one-sided paired t bounds at 95%, df 23, on loss difference (below
0.005 nats per byte), seconds and training targets (each difference against
half the comparator at most zero). Also report whether the upper loss bound
is at most zero. This exercise is separate from the original four tests,
without a joint error guarantee across the two studies. A cheaper recipe
or simple stopping rule can undermine a claim about the value of the probe
even if the six-candidate comparisons pass.

The search sees only training and validation prefixes. Commit a receipt
with the selected recipe, checkpoint, weight digest and purchases before
accessing test. Run unmodified code with no intermediate test feedback to
the controller. Use each policy and seed's actual selected weights, without
storing hundreds of redundant checkpoints on disk. Verify agreement of
all shared measured prefixes, selected weights and scores for ties. Report
any failed attempts. Time excludes registry setup, CUDA process warmup,
code verification, preflight, audit and archival logging after scoring.
