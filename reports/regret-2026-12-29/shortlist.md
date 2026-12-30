# Can three runs replace six?

**A retrospective result worth testing live.** We can combine the earlier reuse rule with the frozen predictor's recipe-only model before training starts. On these previously examined data, that shortlist returned the same final configuration as the reuse pair plus the 60% predictor in 48 of 48 searches. It matched the six-fit rule in 47. The single difference was the first 180k search on *The Mysterious Island*. The following is an exploratory replay designed after seeing the 33-policy study. It supplies no independent replication or measured savings.

## Where the work goes

The six-fit rule picks two learning rates per group at the outset. The previous reuse-plus-predictor policy still paid for all 12 candidates to reach 20%, even though it ignored every curve at the first cut. Running only the six selected candidates through 60% and then finishing three costs 6 × 0.60 + 3 × 0.40 = 4.8 full fits. The previously fitted recipe-only regression can go further and choose a rate in each pair from known settings before any training. We then train those three configurations and pick the one with the lowest final validation loss.

| Replayed selection strategy | Search fit equivalents | Rate search, 36 | Changed menu, 12 |
|---|---:|---:|---:|
| Six-fit rule | 6.0 | 1.669958 | 1.694170 |
| Reuse pairs, keep the lower validation loss at 60% | 4.8 | 1.683906 | 1.694170 |
| Reuse pairs, frozen elimination predictor at 60% | 4.8 | 1.669863 | 1.694170 |
| Reuse pairs, choose from settings before training | 3.0 | 1.669863 | 1.694170 |

Cells show mean fresh-seed test loss in nats per byte from previously measured deployments, weighted equally across six works. The two cheaper schedules are counterfactual allocations. We charge each prefix once. A separate fresh final run changes the reduction in training targets from 50% to 42.9% for three fits, and from 20% to 17.1% for 4.8 fits. None of those percentages measures wall time, energy or dollars. The original 33-policy results and their charges remain unchanged.

The original hybrid plus predictor lost the global validation winner at 20% in just one of 36 rate searches and four of 12 changed-menu searches. On that second menu the six-fit rule and hybrid plus predictor disagreed in two cases. The predictor chose the global validation winner in both, and both retrained models lost to the rule on test. This motivates measuring retraining stability before interpreting more group wins as a product benefit.

## Proposed pilot

1. **Primary test of savings.** Freeze the reuse rule, old recipe-only coefficients and 60% scorer. Train the three proposed configurations to completion. Separately evaluate the original six-fit rule and six-fit GP with expected improvement. Predefine a practical noninferiority margin and a cost target. A suggested pilot threshold is a one-sided 95% upper bound below +0.005 nats per byte against each reference and at least 30% lower measured end-to-end GPU time. Count the normal fresh fit. Declare an inconclusive result if precision is insufficient.
2. **Equal-budget test.** At three full search fits compare the proposed shortlist against a fixed three-rate grid, random selection, three sequential Qwen choices and a GP with two initial trials and one acquisition. Include a simple reuse-only rule picking one prespecified rate per pair. For a dynamic arm, train five candidates to 20%, take three through 60% and finish two, costing 5 × 0.2 + 3 × 0.4 + 2 × 0.4 = 3. Freeze the initial five and the first-cut algorithm on development data. With the same three survivors, compare eliminating one by the sum of its predicted pairwise drop costs against the other two, by recipe settings alone and by current loss. Eliminate the lowest estimated cost or highest loss as appropriate. At 4.8 fits also compare six through 60% and three through completion under the frozen scorer and current loss, with the same six starting configurations.
3. **Transfer and seed stability.** Start with 12 untouched work-level tasks across multiple text sources. Use two predeclared rate menus per task, one familiar and one with new log-spaced rates and randomized group assignments. Use two matched search seeds and three new matched retraining seeds per recipe. Treat tasks as the independent units. Report rates of disagreement, rank reversals, paired loss differences, uncertainty by task and per-menu failures. Do a separate architecture transfer block on small causal Transformers, frozen without target-model recalibration. If observed uncertainty is wide, size the next independent replication from between-task variation.
4. **Operational check.** Execute the pruning schedules live. Log accelerator time from model setup through search, scoring, resume and final training. Separately track cold and warm inference, prompts, output tokens, energy if available, failure and retry costs. Rotate method order across devices. Use one deployment in the normal cost metric and report the extra evaluation seeds and physical benchmark spend separately. Store all decisions before any test score is available. Never choose the best seed.

**Agent extension.** On a separate task block, have Qwen propose a shared pool of 12 legal recipes. Compare Qwen choosing three, the frozen shortlist choosing three and Qwen choosing three with the predicted costs visible. Constrain each pool to three groups of four ordered rates for compatibility. Charge all arms the proposal call and charge subsequent decisions separately. Use a common elapsed-time cap in addition to the training-target cap.

If the static shortlist succeeds and the curve-based arm cannot beat it, the demonstrated product is a cheaper way to choose recipes. A claim of value from learning dynamics needs an advantage over the strongest recipe-only control on the same new tasks and budget.

## Reproduction

From the project root with the [archived run](https://github.com/g4nesh/td-model/releases/tag/regret-search-2026-12-29) restored, run `PYTHONPATH=. .venv/bin/python -B reports/regret-2026-12-29/shortlist.py`. The standalone shortlist function accepts only the plan and frozen coefficients. The audit cross-checks it against the existing plan-only scorer, verifies the sealed bank and each reused deployment, and fails if a choice has no measured fresh test endpoint. [Original report](README.md) · [Full decision ledger](decisions.csv)
