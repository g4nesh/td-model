# Budgeted learning-rate search with an open research agent

This is an exploratory implementation of the last page of the [proposal](../paper/proposal.tex).
The autonomous part is restricted to selecting learning rates for a fixed training
program. Qwen3-32B proposes four new peak rates at a time from a 24-rate menu.
No proprietary API, agent-written code, or general training simulator is involved.

## Frozen design before collection

* Eight new Project Gutenberg works, one paired search seed and one different paired
  deployment seed per work. One work is the unit of comparison. Train on the first
  60k, 120k, 400k or 800k bytes of its training split. No test labels in search.
  See the [source inventory](../catalog/agent-text-20261228/sources.json).
* Each candidate is a 1,825,280-parameter two-block causal mixer with context 64,
  512 byte targets per update and 6,400 AdamW updates. A work shares initialization
  and minibatch order across rates. Log train and validation at 0, 5, 10, 15, 20,
  30 and 100 percent. Complete all 192 search trajectories once as a paid audit.
  Each policy accesses only measurements purchased in its own history. After all
  choices are locked train each unique deployment choice once from scratch and score
  the separate test split, resetting context every 64 bytes.
* Use the same frozen Qwen weights, non-thinking BF16 inference and first proposal
  across policies. Mask decoding to distinct menu letters, sample greedily and
  reshuffle the displayed menu deterministically each round. The remaining menu
  excludes all previous proposals in that history. Report measured outcomes and
  censored observations to Qwen, including the remaining budget. Pick the completed
  finalist with lowest validation loss across funded rounds, breaking ties by lower
  rate. Never choose using deployment outcomes.
* Compare Qwen's own 20% ranking (four rotations to reduce position bias), two
  other model-only strategies (finish all four and take its first two up front),
  the plan-only high_recipe rule, 10%/30% halving (4 to 3 to 2), 20% validation,
  and the fixed predictors in scripts/agent_select.py. Primary predictor high_rp_local
  always retains the largest proposed rate and fills the second slot by nearest
  historical curve matching. Compare to high_recipe and Qwen's own screening.
  Other variants including 75/25 fusions are exploratory. Evaluate first-round
  retention and regret for the identical initial four separately.
* Search has two limits per work and policy. Up to 12 full schedules of training
  targets and 600 single-A100 seconds, with another 75 seconds reserved for deployment
  including test. At the quoted $4.39 per dual-A100 hour this is $0.41156 per work.
  Also evaluate 300 and 450 search seconds by truncating the same histories at
  completed round boundaries as a cost sensitivity. These are retrospective cutoffs,
  the agent sees the primary budget. Charge a proposal and any ranking calls even
  when another policy makes the identical call. Charge measured train, evaluation
  and setup times for purchased stages plus checkpoint and resumption overhead
  based on the split fixture. Charge numeric ranking time. Use full histories
  only to compute the cost ledger, never to select within an unfunded round.
  Report completed work and unused budget. Compare equally provisioned warm agents.
  Report shared installation, model loading, calibration, extra audit runs and
  failed attempts separately. No additional history collection. A restart with
  unknown cost invalidates an equal-cost claim. Model tokens and byte targets
  are different units.
* The primary rule advances only with lower mean fresh test loss than both baselines,
  wins on at least six of eight texts against each, and no loss increase above
  0.01 nats/byte against either. Also count simultaneous wins. Ties do not win.
  Report every corpus, paired uncertainty, cost, token totals and worst regression.
  Do not reinterpret a winning exploratory variant as a primary result.

The bank provides counterfactual outcomes for actual adaptive Qwen queries.
Policy costs are estimates from timed segments, distinct from total pod spend.
Training is uninterrupted in the audit bank. Split restoration, matching full
training and sibling isolation must pass on both GPUs first. The original
full-study protocol remains separate and unfrozen.
