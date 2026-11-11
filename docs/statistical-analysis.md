# Statistical analysis and decision protocol

**Status: proposed protocol, not experimental evidence.** This document defines what each stage can establish and how prospective results will be analyzed. It does not assert a powered sample size, validated calibration, or available GPU allocation. Operational state and branch semantics are specified in [branching-protocol.md](branching-protocol.md); comparator selection is specified in [baselines-and-ablations.md](baselines-and-ablations.md). Register the concrete choices in [study-template.json](../protocols/study-template.json) before the corresponding stage starts.

## 1. Stages and permitted claims

| Stage | Purpose and experimental units | Permitted interpretation |
| --- | --- | --- |
| E0: restoration and profiling | Tiny deterministic jobs, interrupted/resumed controls, sibling isolation, and representative continuation profiles. | Engineering acceptance and measured resource requirements. No predictor-performance claim. |
| E1: public-data reproduction | Source-defined tasks and groups; reproduce a specified published split and metric with pinned data and preprocessing. | A reproduction or explicitly labeled partial reproduction on that protocol. Passive curves do not identify mid-run action effects. |
| E2: engineering pilot | Eight parent trajectories at one model size and one data domain; one checkpoint at 50% of terminal tokens; nine LR/weight-decay multiplier pairs in `{0.5, 1, 2}²`, including unchanged. | Seventy-two correlated branch outcomes, including unsuccessful outcomes, for pipeline debugging, descriptive model comparisons, and planning. Not a confirmatory transfer study. |
| E3: prospective primary evaluation | Fresh independently sampled recipe families from a declared population. One primary parent is designated per family before outcomes; source training, development, calibration, and sealed evaluation families are disjoint. | A fixed candidate's performance against frozen comparators on new parent families within the declared setting. Sample sizes and budgets are frozen after pilot-based planning. |

E2 uses grouped cross-validation only as a descriptive diagnostic. Keep all branches, checkpoints, windows, seeds from a related family, and augmentations in the same fold. Fit preprocessing inside each training fold. If choices are made using these cross-validation scores, label the selected score as development performance; do not present it as an unbiased estimate for the chosen model. A nested procedure can reduce selection bias, but eight parents still cannot establish reliable transfer, rare-failure rates, or a useful calibration guarantee. If too few independent families remain for grouped folds, report fixed-recipe descriptive predictions instead of fabricating additional independent folds.

E2 outcomes remain development evidence. They may later be included in a documented source-training pool, but never become untouched calibration or prospective test observations. An E1 reproduction's repeatedly inspected public evaluation set also remains separate from E3's sealed test.

Scale, domain, joint-action, and architecture shifts are separate secondary analyses unless separately preregistered with their own cohorts and inferential allocation. Do not pool them with the primary new-parent evaluation or select the best shift direction afterward. A different seed is not a different architecture, and a held-out multiplier combination is not an unseen intervention type.

## 2. Population, grouping, and weighting

Define a `family_id` from the recipe-generation mechanism before seeing outcomes. Near-duplicate configurations, related seed sweeps, common initialization constructions, and other shared sources of dependence belong to the same family. Families must be generated independently under a frozen sampling rule, not assembled by selecting convenient completed runs. Document the rule and the supported range of configurations; conclusions concern this population, not all language-model training.

For E3's default primary analysis:

- Fix one model/data setting, the checkpoint fraction, action menu, terminal token horizon, and permitted observations.
- Sample a fixed launch cohort of `N_launch` independent families from the declared recipe population. Designate exactly one primary parent within each family before training, by a fixed rule or recorded random draw.
- Apply the same frozen checkpoint-eligibility rule before either policy acts. The one-decision estimand conditions on reaching that eligible checkpoint. Let `G` be the number of eligible designated primary parents, and give each equal weight, `1 / G`. Report pre-checkpoint failures and costs against `N_launch` separately; never replace them with favorable survivors. Repeated seeds or additional parents in that family are supporting replicates and do not increase `G`.
- Freeze the candidate, comparator, inference randomness, fallback rule, and action-selection tie break. If inference randomness is part of deployment, draw its seed independently per family under a frozen rule and include it in the target distribution.

These choices make the primary paired outcome a categorical observation from each independent eligible family. The exact binomial bounds below require independently and identically sampled families conditional on the frozen fitted policies and common pre-action eligibility. Eligibility must not depend on either policy's later actions or outcomes. A fixed heterogeneous convenience collection is not automatically such a sample. If several cells must be combined, preregister their population weights and a stratified analysis before collection; do not apply the pooled binomial calculation to arbitrary fixed quotas. Power planning must include the chance that `G` is smaller than `N_launch`; do not add launches afterward because too few parents survived.

For secondary summaries involving multiple parents, first average parents within each family and then average families. For repeated checkpoints or controller decisions, use registered within-parent weights and retain the entire trajectory as a cluster. Do not give a long run, a large family, or a run with more logged windows more inferential weight. Report family count, parent count, checkpoint count, and branch count separately.

The primary result conditions on the particular fitted candidate and selected comparator. Variation from refitting the predictor requires separate outer training replicates; many test parents do not estimate that source of uncertainty.

## 3. Freeze and seal before prospective collection

The registration must resolve at least these symbolic choices:

| Choice | Required content |
| --- | --- |
| Population and partitions | Family construction/sampling, primary-parent designation, source train/development/calibration/test manifests, counts, and allowed overlap checks. |
| Policies | One candidate artifact, one strongest development-selected comparator, unchanged policy, permitted input/probe budget, inference seed rule, fallbacks, tie breaks, and artifact hashes. |
| Outcome | Terminal horizon, evaluation examples and aggregation, metric direction, success/failure criteria, numerical tolerances, and label-adjudication rules. |
| Primary estimand | `family_weighted_paired_win_score`, practical loss tie tolerance `epsilon_loss`, and minimum excess win score `delta_win` above 0.5. |
| Reliability guardrail | Maximum acceptable excess failure probability `delta_failure`, with its operational justification. A positive margin permits that amount of excess risk; it is not a claim of zero increased failure. |
| Inference | One-sided `alpha`, method `paired_categories_clopper_pearson_bonferroni`, comparison order, missing-outcome bounds, planning assumptions, and power/precision report. |
| Resources | Planned families, total allocation, retry allowance, evaluation budget, stopping conditions, and treatment of budget exhaustion. |

The template's unresolved confirmation fields are not executable defaults. Numbers for E3 must be selected and frozen after E0/E2 measurements and planning. In its `confirmation` section, `practical_loss_tie_epsilon` is `epsilon_loss`, `minimum_practical_effect` is `delta_win`, and `failure_noninferiority_margin` is `delta_failure`. `power_target` and `power_analysis_ref` describe the planning target and evidence; they do not certify achieved power. Record the complete inference method and category/threshold rules in the plan identified by `inference_plan_sha256`.

Select model structure, features, and the strongest comparator using source training/development only. Specify the comparator-selection metric, failure handling, and tie break in advance. Finish these choices before fitting the final calibration procedure on separate source-calibration families. Calibration can estimate the parameters of a previously chosen calibration rule; it must not become another unrestricted model-selection set. Freeze the resulting policy before prospective E3 outcomes exist.

Seal final evaluation outcomes and language-model test examples from predictor fitting, threshold tuning, candidate selection, and the controller. The branch evaluator may record them, but the decision process cannot inspect them. The training/validation/test split of text examples is distinct from the train/development/calibration/test split of parent families; both separations are required.

Precommit the candidate's and comparator's decisions before revealing the nine terminal branch outcomes for that parent. Registered real probes may inform a policy, but they must use only their authorized early observations, with their costs recorded. The fully executed branch oracle is evaluation information, never a decision input.

No repeated test peeking, post-hoc margin changes, sample-size extension after inspecting effects, or swapping a losing comparator. Outcome-blind infrastructure monitoring is allowed under a fixed rule. An emergency stop is recorded as such and yields an incomplete study, not an automatically valid early efficacy result. Sequential efficacy testing requires a separate preregistered design. A candidate changed after test inspection needs a fresh prospective cohort.

## 4. Terminal statuses and unidentified labels

For each parent/action, retain the terminal status and reason separately from its loss:

| Status | Statistical treatment |
| --- | --- |
| Successful terminal continuation | Finite validated terminal metric after the prescribed horizon and evaluation. Eligible for loss comparisons. |
| Algorithmic failure | Predefined divergence/nonfinite state or other recipe-caused failure. Retain as failure, without inventing a terminal loss. |
| Action-induced resource failure | For the fixed-horizon study, a verified action-induced OOM under the frozen isolated allocation/batch/precision contract. Count in the operational failure endpoint; report separately from numerical divergence. |
| Infrastructure-censored or unadjudicated | Exogenous interruption, storage outage, corrupted observation, unexplained cause, or an incomplete job whose result remains unknown. Do not declare it a success or algorithmic failure. Apply the missing-outcome rules below. |
| Integrity-invalid | Restoration, sibling isolation, hashing, data visibility, or evaluator checks failed. Quarantine the affected block and investigate; invalid data cannot become a scored policy failure or a selected favorable subset. |

In default fixed-horizon E3 collection, a resource/time cap that stops an unfinished branch is `budget_censored`. Exhausting the overall collection allocation is also an incomplete study observation, not evidence that its recipe fails. A later deployment study may preregister inability to finish within a **per-run deployment envelope** as a resource-failure endpoint, but that is a distinct estimand and must not retroactively relabel E3 censoring. Exhausted infrastructure retries remain infrastructure-censored, regardless of the total retry cost.

Use a finite, outcome-independent retry policy for exogenous faults. Resume the identical action/state when possible. Retain every attempt and its cost. Do not silently replace a failed action with a gentler action, rerun until a lucky result appears, or replace inconvenient parent families. Adjudication uses predefined evidence rules and should be blinded to candidate/comparator identity where practical. Ambiguous causes remain unresolved; an action-induced OOM is not reclassified as a random machine outage.

Let `a0` be unchanged, `S_a` indicate successful continuation, and `L_a` be its terminal loss only when successful:

```text
advantage(a) = L_a0 - L_a                    only if S_a0 = S_a = 1
best_successful_loss = min{L_a : S_a = 1}   only if the menu is resolved and nonempty
regret(policy) = L_selected - best_successful_loss
                                               only if the selected action succeeds
```

If unchanged fails, action advantage is undefined even when another action succeeds; that is a rescue outcome, not an arbitrarily large numeric benefit. If every action fails, the successful-action oracle and regret are undefined. If any potentially competitive branch remains unresolved, the full-menu oracle is generally unidentified. Report that status rather than calling the best observed branch the complete oracle. An interrupted early curve does not identify final loss. Joint-interaction labels require all four relevant successful outcomes (unchanged, each component, and joint action).

Loss training uses only identified numerical targets, and must state the resulting successful-outcome support. Failure prediction uses retained terminal-status labels separately; censored labels do not become negative examples. Failure filtering changes the target population and must be visible in every training/evaluation manifest.

## 5. Primary estimand: failure-aware paired win score

For primary parent `i`, compare frozen candidate `P` with comparator `B`. A success takes precedence over an operational failure. When both succeed, compare their final losses using the preregistered tolerance `epsilon_loss >= 0`:

| Paired outcome | Score `W_i(P,B)` |
| --- | ---: |
| P succeeds and B fails | 1 |
| P fails and B succeeds | 0 |
| Both succeed and `L_B - L_P > epsilon_loss` | 1 |
| Both succeed and `L_P - L_B > epsilon_loss` | 0 |
| Both succeed with absolute loss difference at most `epsilon_loss`, or both fail | 0.5 |
| Either relevant terminal status/loss is unresolved and the comparison cannot be determined | Unknown, bounded by the feasible subset of `[0, 1]` |

The estimand is `theta_W(P,B) = E_family[W_i]`, equivalently `0.5 + 0.5 × (Pr(win) - Pr(loss))`. Estimate it with the mean over the `G` predesignated primary parents. An identical selected action uses its same recorded outcome for both policies and is a tie; it is not independently rerun to create artificial differences.

Freeze `epsilon_loss` in the metric's native units using numerical reproducibility, practical relevance, and development evidence. Freeze `delta_win >= 0`, the required excess win score above 0.5, before final evaluation. These parameters serve different purposes: one defines which successful losses are meaningfully different, the other defines how often the candidate must win after ties are counted.

This preference score makes the treatment of failures explicit without imputing a failure loss. It does not measure the magnitude of all loss improvements, expected loss over failed runs, or universal dominance. Many small wins can coexist with a few large successful-run losses. Always accompany it with the loss, harm, and status diagnostics below. Two failed policies tie; a cohort of failures cannot yield superiority.

## 6. Exact bounds and fixed comparison order

Use the preregistered one-sided error level `alpha`. With `G = 0`, no primary estimate or interval is defined and the study is inconclusive. Otherwise define `L_CP(k,G,q)` and `U_CP(k,G,q)` as one-sided Clopper–Pearson binomial bounds with tail probability `q`. For implementation, they are the beta quantiles:

```text
L_CP(k,G,q) = 0                                      if k = 0
             BetaQuantile(q; k, G-k+1)               otherwise
U_CP(k,G,q) = 1                                      if k = G
             BetaQuantile(1-q; k+1, G-k)             otherwise
```

With `k_win` and `k_loss` from all primary families, a conservative one-sided `1-alpha` lower bound for the win score is:

```text
lower_W = 0.5 + 0.5 × [L_CP(k_win,G,alpha/2) - U_CP(k_loss,G,alpha/2)]
```

The two category counts are dependent, but the Bonferroni union bound remains valid. This interval is intentionally conservative; do not replace it after observing results because another method is more favorable. For a two-sided `1-alpha` interval, use `alpha/4` for each of the four component binomial tails and form the lower/upper differences accordingly.

Let `F_P` and `F_B` indicate operational failure. The mandatory guardrail estimand is the paired risk difference:

```text
delta_F(P,B) = Pr(F_P=1,F_B=0) - Pr(F_P=0,F_B=1)
            = Pr(F_P=1) - Pr(F_B=1)
upper_F = U_CP(k_10,G,alpha/2) - L_CP(k_01,G,alpha/2)
```

Here `k_10` counts candidate failure/comparator success, and `k_01` the reverse. Both-failure families are retained in `G` and in the reported failure table, even though they cancel from the risk difference. Report each arm's absolute failure rate, all four paired-status counts, and failure subtypes; a small difference between two bad policies is not low absolute risk.

The primary decision gate requires **both**:

```text
lower_W > 0.5 + delta_win
upper_F < delta_failure
```

The joint claim is an intersection–union test: both performance and the reliability guardrail must pass at the registered one-sided level. It establishes the stated preference improvement subject to the allowed failure margin, not equality of failure rates or unconditional mean-loss superiority.

Apply this gate first against the strongest development-selected baseline. Only if both components pass, apply the same gate against unchanged training. This fixed sequence controls familywise error for these ordered composite claims; a failure at the first gate stops confirmatory declarations at the second, although estimates for both are still reported. If the selected baseline is unchanged, there is one distinct comparison. Declare an overall primary success only when every required distinct gate passes.

Other predictor variants, ablations, endpoints, cell-wise results, and shift directions are exploratory with clearly labeled intervals. If confirmatory claims for them are needed, preregister a separate multiplicity allocation (for example Holm correction within a named family) before collection. Do not turn an exploratory favorable endpoint into the primary result.

## 7. Missing outcomes and reliability with rare events

Keep every eligible designated family in the primary denominator, including families with unresolved infrastructure outcomes after the checkpoint. Report identified wins/ties/losses, unknown comparisons, and completeness. Give the partially identified point-estimate interval by assigning each unknown score its feasible minimum/maximum. If infrastructure censoring prevents determining checkpoint eligibility itself, report that count against `N_launch` and bound the inference over feasible eligibility assignments as well as paired outcomes; do not silently assume those parents were ineligible. No confirmatory declaration is supported unless the adverse compatible bound passes.

For confirmation, compute the adverse compatible bound: use the smallest feasible `k_win` and largest feasible `k_loss` in `lower_W`; use the largest feasible `k_10` and smallest feasible `k_01` in `upper_F`. Preserve the original `G`. Using broader category bounds than jointly feasible is conservative. Missing losses can leave the win comparison unknown even when failure statuses are known, so use endpoint-specific missingness bounds. A complete-case analysis is only a labeled sensitivity analysis, never a replacement primary analysis.

Outcome-dependent truncation is especially dangerous: early stopping a weak-looking branch makes its final loss unknown unless the registered target explicitly includes that stopping policy. Do not assume censoring is independent of eventual performance. If unresolved cases prevent the gate from passing, report the result as inconclusive under the registered missingness analysis; do not delete them or extend the sample after looking at effects.

No failures observed is not evidence of zero failure probability. For `G` independent Bernoulli observations with zero events, an unadjusted one-sided `1-q` upper bound is `1 - q^(1/G)`. The paired guardrail uses its allocated tails, not a zero-width bootstrap interval. Eight independent observations with no events still have an approximately 31% one-sided 95% upper bound for an arm's event probability; correlated seeds provide less independent information. Small studies generally cannot establish a small failure margin. State the upper bound and the accepted margin rather than saying the method is safe or has no increased failure rate.

## 8. Secondary loss, regret, harm, and interaction analyses

For each paired comparison, define `C_i = 1` only when both selected continuations successfully reach the same terminal endpoint with measured loss. Report:

```text
common_success_effect = sum_i C_i × (L_Pi - L_Bi) / sum_i C_i
```

This is a conditional successful-common-support estimand; a negative value favors the candidate. The paired difference also equals `regret(P)-regret(B)` wherever the full-menu oracle exists, since the oracle cancels. Consequently a selected-action loss difference can be identified even when an unselected branch prevents an absolute regret calculation. Never describe the conditional effect as a full-cohort loss benefit.

Report absolute regret only on the explicitly identified menu/selection support, together with its denominator, unresolved-menu count, all-action-failure count, and each policy's selection-failure rate. Give paired comparisons on common support instead of comparing two different survivor subsets. If no parent has common successful support, the conditional estimate is undefined, not zero.

With supporting replicates, use fixed base weights `w_gj = 1 / (G × m_g)` and compute the conditional effect as `sum(w*C*difference) / sum(w*C)`. The denominator is weighted common-success coverage, not a new arbitrary family weighting. Also report raw parents and independent families contributing to the estimate.

Use whole-family paired bootstrap intervals for these descriptive ratios, resampling all associated parents, branches, windows, and both policies together. Specify bootstrap seed and replicate count before analysis. Report bootstrap draws with empty support as undefined; do not silently remove them and present the remainder as a calibrated interval. With few contributing families, label intervals unstable and emphasize the individual family effects. Such bootstrap intervals are approximate and do not replace the exact primary gate.

Required diagnostics include terminal-loss differences and their tails on common support; frequency of harmful successful interventions versus unchanged using a frozen harm tolerance; rescue and new-failure frequencies; action frequencies including fallback/abstention; and success/menu coverage. A failed unchanged action has no numerical advantage denominator. For all these conditional rates, show the numerator, eligible denominator, and full-cohort count.

Interaction estimates require a successful matched four-branch comparison at the same horizon. Compute `advantage(A+B)-advantage(A)-advantage(B)` within parents, then aggregate families. Do not select the most positive interaction cell and report its unadjusted interval as confirmation. Held-out-combination inference needs its separately frozen training exclusions and testing protocol.

## 9. Uncertainty and calibration

Calibration families must be disjoint from predictor fitting and model selection. Calibration/evaluation records retain family IDs; nine actions and many windows from one parent are not independent calibration examples. Report failure Brier/log scores and reliability plots with family-level uncertainty, plus the observed number of positive events. A classifier with no observed failures has not demonstrated useful rare-failure discrimination.

Prediction intervals for numerical advantage are evaluated only where the advantage is defined. Report that support, coverage, interval width, and selected-action coverage. Marginal per-action coverage does not imply that the action selected for its favorable predicted benefit has the same coverage, and an ensemble's spread is not automatically a calibrated interval.

If interval-based action selection is used, preregister either a simultaneous procedure over the whole action menu or an independently calibrated selection-aware procedure. One possible simultaneous construction uses the maximum standardized residual over eligible actions as one score per calibration family; the score definition, menu, eligibility, quantile, and family aggregation must be fixed before test. In particular, fitting scores only on all-success families restricts the coverage claim to that population; it does not cover failures or imply coverage under domain shift.

For split-conformal-style calibration with `n_cal` independent family scores, document the finite-sample order statistic `ceil((n_cal+1)*(1-alpha_cal))`. If that index exceeds `n_cal`, a finite empirical interval at the requested level is unavailable without additional assumptions; do not silently use the maximum and advertise the target coverage. Repeated parents per family require a valid group-level construction, not treating them as extra exchangeable rows.

Freeze abstention/fallback thresholds before test and report risk/coverage curves as diagnostics across thresholds, identifying the one deployed threshold. Calibrating marginal scores, selecting a threshold on the test curve, and then reporting its apparent coverage is not validation. Assess scale/domain/architecture shifts separately; calibration under source exchangeability provides no automatic shifted-distribution guarantee.

## 10. Planning sample size and stopping rules

E0 profiles actual accelerators, throughput, evaluation/I/O overhead, and failure/retry costs. E2 supplies preliminary paired-category frequencies, loss scales, family variation, and candidate failure modes. Its eight parents are too few to identify rare-event rates or precise power. Do not treat its observed best model or effect as a known population parameter.

Before E3, produce a planning report that:

1. Sets the primary population, `epsilon_loss`, `delta_win`, `delta_failure`, `alpha`, desired power or precision, and available compute independently of test outcomes.
2. Simulates joint paired success/failure and successful-loss outcomes, preserving their dependence, across a range of plausible pilot-compatible effects and failure rates. Use uncertainty intervals and adverse plausible scenarios, including rare failures absent from the pilot; do not simulate only the plug-in best case.
3. Applies the exact registered bounds, missing-outcome rule, and ordered joint gates in every simulated study. Evaluate both power at meaningful alternatives and false-positive behavior at boundary/null scenarios. Report Monte Carlo uncertainty and assumptions.
4. Includes the chance of inadequate common-success support, infrastructure censoring, and the cost of supporting replicates. Compare spending compute on more independent families with spending it on repeated seeds or extra checkpoints.
5. Chooses and freezes source train/development/calibration/test family counts, the primary-parent rule, maximum resource allocation, and the final analysis script/version before prospective outcomes are opened.

Power depends on the whole paired-category distribution, not just a mean effect or nominal branch count. If plausible sample requirements exceed available resources, retain the study as exploratory or narrow its claim; do not label an affordable fixed count as powered. An exact but wide interval is an honest result. Supporting replicates estimate within-family variability but cannot substitute for new families in the primary binomial analysis.

The fixed design ends at the registered family count or an operational stop specified in advance. Do not run additional families until significance appears. A later extension is a separately registered new study with fresh outcomes, or follows an explicitly planned sequential analysis; it is not appended silently to the first test.

## 11. Prospective controller and cost evaluation

One-step branch results do not establish closed-loop savings. In the later controller study, pair methods by initial task/seed and hardware block, randomize execution order where feasible, and let each controller produce its own subsequent states. After the first different action, telemetry and checkpoint states diverge: do not feed one arm's future state to another or treat individual decisions as independent replicates. Aggregate outcomes and costs at the original family/trajectory level.

Freeze a quality target, evaluation cadence, target-reaching rule, and common resource horizon `tau` before evaluation. At the first registered evaluation satisfying the rule, record time and cumulative measured GPU work. Report target-attainment probability by `tau`, algorithmic/resource failures, and the distribution of time/work among successful attainments. Successful-only mean time is not a system-efficiency estimand.

For a complete attempt, define restricted target time `T_restricted = min(T_hit, tau)`, where a target never reached, including an algorithmic failure, has `T_hit = infinity`. Assigning `tau` here is the explicit definition of time without target attainment within the allowed horizon, not an imputed terminal loss or actual consumed compute. Report it alongside actual consumed GPU/wall time and the target-hit indicator. A stopped failed run may consume little compute; that alone is not efficiency.

An exogenously censored attempt before `tau` has unknown target outcome and restricted time bounded by its observed duration and `tau`. Use missingness bounds or a preregistered justified censoring model. Do not use Kaplan–Meier or a complete-case average without defending its independent-censoring assumptions; failure-induced stopping is not ordinary benign censoring.

Count probes, discarded branches, retries, calibration/telemetry overhead, compilation, inference, evaluation, and allowed recovery according to the resource definition. Report GPU-seconds and hardware, wall time, and external agent/API usage separately; do not add incompatible units. Distinguish measured deployment cost from offline corpus/predictor development cost and disclose both. Normalized token-work estimates are planning quantities, not measured GPU hours. Amortization is meaningful only with a positive measured per-deployment saving under the same target-attainment and reliability criteria.

## 12. Required result record

Publish the frozen registration and deviations, data/model/code hashes, all designated family IDs and statuses, selected actions before outcome reveal, and an analysis manifest. Keep large checkpoints and raw artifacts outside Git while retaining their compact provenance manifests.

The primary table contains `G`, known/unknown comparisons, win/tie/loss counts, win-score identification interval and confidence bound, all four paired success/failure counts, both arms' absolute failure rates, risk-difference bound, registered margins, and each gate's outcome. Secondary tables show support denominators, common-success loss/regret, harm/rescue counts, calibration, and actual resource use.

Use “passes the preregistered two-part criterion,” “does not pass,” or “inconclusive” with the measured bounds. Failure to establish superiority is not proof of equivalence. Failure to reject increased risk is not evidence of safety. A successful E2 pilot is permission to plan a prospective study, not a substitute for one.
