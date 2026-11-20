# Baselines, ablations, and the benchmark ladder

**Status: proposed full comparison protocol.** A subset of numerical baselines is implemented; the [experiment runbook](experiment-runbook.md) and [November 20 GPU report](../reports/gpu-2026-11-20/README.md) distinguish executed work from this broader ladder. This document specifies comparisons for [the experiment plan](experiment-plan.md). Complete the workload, split, budget, and statistical fields in [the study registration](../protocols/study-template.json) before collecting confirmatory outcomes. Checkpoint and action semantics are defined in [the branching protocol](branching-protocol.md); endpoint definitions and inference are defined in [the statistical analysis plan](statistical-analysis.md).

The objective is to find out whether a learned predictor makes better training decisions at a useful cost. A numerical encoder, a Transformer trained from scratch, checkpoint branching, and interaction features are candidate mechanisms, not evidence of novelty. A result against one comparator does not establish superiority over an unexecuted method.

## 1. Three experiments with different claims

| ID | Data and decision | Required comparison | What it can establish |
| --- | --- | --- | --- |
| E1: public outcome prediction | Pin NCPL's public logs and published source-specific ID/OOD splits. Predict final loss; run intermediate-loss prediction as a separate task. | Training-only scaling fits, numerical trees and MLP; add a scratch sequence model and Qwen only when their measured budgets are meaningful. | A diagnostic comparison on a public configuration-to-outcome benchmark. Public validation labels are already exposed, so this is not a prospective confirmation of generalization. |
| E2: branch feasibility | Eight independent parents, one checkpoint at 50% of each parent's registered token budget, all nine LR/WD actions. | Unchanged, a fixed cheap controller, retrieval, additive/product-feature models, trees and a small MLP. | Whether restoration works, actions differ enough to measure, cheap models have useful signal, and collection/fitting fit the budget. Seventy-two outcomes are not 72 independent runs. No superiority or broad transfer claim. |
| E3: prospective confirmation | Fresh parent families from one frozen target population; one intervention per registered checkpoint. | One frozen candidate against the strongest eligible frozen development baseline, followed by unchanged in a fixed testing order. | One prespecified claim about decisions on new parents. Scale, domain, composition and repeated-control studies are separate registrations or explicitly secondary diagnostics. |

The eight E2 parents and any outcomes used to design features, choose actions, set thresholds, estimate variance, select a baseline, or debug a selector are development data. Do not relabel them as E3 test data. Do not expand to the older 32-parent/three-checkpoint proposal merely to reach a round outcome count: independent-parent counts must follow profiling and the power plan.

E3's primary endpoint is the **family-weighted paired win score**, with the failure-risk guardrail in the statistical analysis plan. Predesignate one primary parent per independently sampled recipe family; additional seeds are supporting replicas, not additional independent primary observations. A successful continuation beats a registered algorithmic or operational resource failure, including action-induced OOM under the fixed per-run allocation. When both succeed, the frozen loss tolerance determines win, tie or loss; two failures tie. Exhausting the overall collection cap or the exogenous-infrastructure retry allowance leaves outcomes unresolved, rather than classifying the action as failed. Unresolved outcomes enter the registered bounds. The candidate must clear the registered practical-effect and failure-risk criteria against the development baseline before the ordered comparison against unchanged can support a claim. Common-success terminal loss differences and action regret are important secondary results, not a replacement primary endpoint chosen after seeing failures.

## 2. E1: preserve what NCPL actually predicts

### Source and split fidelity

Pin the [NCPL code](https://github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law), [dataset](https://huggingface.co/datasets/zhqwqwq/NCPL-Pretraining-Logs), preprocessing and model revisions. Record hashes and exact original run identifiers. The [paper](https://arxiv.org/html/2602.10300) reports 5,130 retained runs: 3,225 training, 796 ID validation and 1,109 OOD validation. Runs with model size greater than 430M form OOD validation; remaining runs are grouped by `(optimizer, model size, data size)` before the 8:2 training/ID split. Use released assignments when available. If they cannot be recovered exactly, label the result a reconstructed split and publish the new manifest; do not call it an exact reproduction.

Keep Marin and StepLaw results separate. Preserve the source's definition of the loss, final checkpoint, token count, tokenizer, data recipe, and any smoothing or filtering. The Marin target is **C4-en evaluation loss**, whereas StepLaw uses **smoothed pretraining loss**; neither is automatically the outcome-validation loss used in E2/E3. Verify the exact field and aggregation in the pinned release rather than treating the paper's general term "pretraining loss" as one shared metric. Loss values from different tokenizers or datasets are not directly comparable measures of quality. Report per-source metrics; do not pool raw MAE across sources without a separately justified, training-only scale convention.

Before fitting, audit run counts, duplicated configurations, missing fields, failures excluded by the release, and the relationship between source steps and tokens. An absent or filtered failed run is not a successful example. NCPL's filtered corpus cannot validate a failure-risk model. Hold all intermediate points from one run in the same split. Fit transformations, numeric normalizers, categorical vocabularies and residual scaling laws on training groups only.

Because public ID/OOD labels and reference results can influence the present research, E1 remains diagnostic even if the original split is reproduced. Tuning uses a new parent/group-disjoint development allocation inside the published training split. Inspect published validation only after the E1 configuration is frozen and record any subsequent iteration as a new diagnostic version. Prospective E3 outcomes must come from new runs.

### E1 model ladder

| Order | Model | Required controls |
| --- | --- | --- |
| 1 | Per-source training mean; Chinchilla-style `(N,D)` fit; per-optimizer scaling fit where data support it | Fit every coefficient on training groups. Match the paper's fitting rule when claiming reproduction, including selection of the best training run at each `(N,D)`. A differently fitted law is a separately named baseline. |
| 2 | Gradient-boosted trees and a small numerical MLP | Use the same admissible configuration fields. Include missingness indicators. Compare raw-loss and scaling-residual targets under the same training/development support. |
| 3 | Small scratch sequence model | Add only after measuring the simpler models and finding sufficient training signal. Fix input precision, field ordering, size and context limit. Compare with the MLP on the same fields and examples. |
| 4 | Qwen-based numerical regressor, plus published NCPL checkpoint evaluation if provenance is compatible | Distinguish a checkpoint evaluation from a controlled refit. NCPL uses numerical MLP embeddings, a regression head and scaling residuals, not just a text prompt. Match its architecture/protocol for an NCPL reproduction, or label changes. |

Final-loss prediction and intermediate-loss prediction have distinct training rows and budgets. For the latter, copy the source's checkpoint-sampling and progress-field rules, weight runs explicitly so long runs do not dominate merely by providing more points, and show both run-weighted and point-weighted diagnostics if they differ. A query at a requested training fraction is not conditioning on an observed live training prefix.

The following are **source-reported final-loss OOD values**, transcribed from NCPL Table 1 for orientation. They are not TD Model results, acceptance thresholds, or values to tune toward on exposed validation labels.

| Source | Method | MAE | RMSE | Spearman correlation |
| --- | --- | ---: | ---: | ---: |
| Marin | NCPL, fine-tuned 1.7B | 0.0168 | 0.0239 | 0.9299 |
| Marin | NCPL, scratch 135M | 0.0266 | 0.0347 | 0.9421 |
| Marin | XGBoost | 0.0325 | 0.0375 | 0.9227 |
| StepLaw | NCPL, fine-tuned 1.7B | 0.0223 | 0.0345 | 0.9837 |
| StepLaw | NCPL, scratch 135M | 0.0199 | 0.0284 | 0.9910 |
| StepLaw | XGBoost | 0.0246 | 0.0332 | 0.9863 |

The scratch 135M model already outperforms fine-tuned Qwen on several StepLaw metrics, while fine-tuning reduces Marin prediction error. This motivates testing representation and data coverage; it does not establish that a bespoke model will beat Qwen on interventions. If Qwen is not executed with a comparable protocol, report that comparison as **not run**, not as a win.

## 3. E2: make inexpensive controls difficult to beat

Use the registered nine actions `A = {0.5, 1, 2} × {0.5, 1, 2}` and nonzero baseline weight decay. Each pair is applied to the original registered baseline policy, preserving scheduler progress and optimizer state. All branches reach the same terminal token count. Unchanged is `(1,1)` and remains available to every selector. The branching protocol determines whether its exactly matched parent continuation can be reused.

Plan eight parents, not eight parents selected for surviving to the checkpoint. Collect all nine outcomes from every eligible midpoint checkpoint before inspecting aggregate action rankings, subject to the registered resource/failure policy. A pre-checkpoint failure remains an attempted parent without an eligible fork. Retain unsuccessful outcomes. Do not replace an unfavorable parent or seed. If collection cannot finish, report coverage and missingness before fitting; missing labels cannot be assumed to identify the best action.

Use group-disjoint exploratory evaluation, such as leave-one-parent-family-out predictions with fixed cheap model specifications. Keep all sibling branches together. These repeated folds are diagnostics, not independent experiments, and model choices made from them consume the development data. With eight parents, uncertainty calibration and cross-domain results are feasibility checks; do not claim calibrated OOD coverage or a statistically established winner.

| Comparator | Frozen definition or development choice | Why it is required |
| --- | --- | --- |
| Unchanged | Continue the already selected baseline recipe. | Measures whether intervention helps at all. |
| Best fixed action | Choose one action using development parents only; apply it to every new parent. | Detects a globally poor baseline recipe or an always-helpful change masquerading as state-dependent prediction. |
| Uniform random action | Uniform over the feasible menu, with a separate logged selector RNG. Report expected performance over the menu when all labels are available. | Estimates the value of selection rather than the average attractiveness of the menu. |
| Plateau controller | Prefix-only loss trend rule; finite threshold and action choices selected on development data. | Represents cheap reactive control. No outcome-validation loss after the decision may enter its rule. |
| Nearest-neighbor retrieval | Training-only metric-normalized state/configuration distance; retrieve matched action outcomes. Freeze distance, neighbor count and unsupported-action fallback. | Tests whether similar cases suffice. Do not retrieve a sibling or a held-out parent's outcome. |
| Additive action model | `b(state) + f_LR(state, m_LR) + f_WD(state, m_WD)` with a shared capacity limit. | Tests whether the apparent joint effect needs interaction modeling. |
| Optimizer-informed product baseline | Add actual baseline LR/WD, their multipliers, and effective AdamW decay `lr(t) × weight_decay(t)` over the remaining schedule, with a small regularized numerical model. | AdamW already couples LR and weight decay analytically. Recovering this product is not a newly discovered interaction. |
| Trees and small MLP | Full eligible numerical state, action and history summaries. | Establishes whether a sequence/set architecture is needed. |
| Direct action policy | Classifier/ranker trained on the same complete action outcomes and tie/failure rules. | Tests whether explicit numerical advantage prediction adds value. |

These controls need not all be expensive separate learning systems. Reuse the frozen feature pipeline and outcome matrix. Choose the strongest eligible development baseline for E3 by the registered primary selection rule and tie-breaker; retain unchanged as the ordered second comparator. Do not choose a deliberately weak baseline because it makes the candidate look better.

## 4. Freeze model selection and resource limits

The following is a proposed maximum, to be profiled and frozen before fitting rather than interpreted as a GPU allocation:

- Per eligible learned family: at most **six prespecified hyperparameter configurations × three fixed predictor-training seeds**, or 18 fitting attempts. A seed is not a new independent training parent.
- Publish the exact configuration allowlist and seed list in the registration or a hashed linked manifest before the search. A failed or timed-out fitting attempt counts against both trial and resource caps. Repairs that change a model specification create a documented development revision; no such revision follows inspection of E3 outcomes.
- Apply a common measured development resource ceiling to the families in a claim: record accelerator model, GPU-seconds, CPU-seconds, peak memory and wall time. Choose the ceiling after a smoke profile; leave it unresolved until measured. A trial limit alone does not make a 1.7B model and a tree compute-matched.
- Simple models may stop early and spend less. Do not force them to waste compute to equal a maximum. Disclose actual consumption as well as allowed maximums. Report separate model-quality-at-fixed-data and quality-versus-cost panels when budgets differ.
- Pre-register early stopping, training/development/calibration groups, checkpoint selection, maximum epochs, and final refit/ensemble rules. Do not select the best seed on final outcomes. A three-member ensemble's three fits and inference cost count in full.
- E2 can use fewer fixed configurations and one training seed per model to stay inexpensive. Do not infer E3 precision from E2's apparently best seed or best fold. Expanding to temporal models, large ensembles or Qwen requires a new measured development budget; it is not automatic.

For E3, freeze the candidate and selected reference, weights/checkpoints, preprocessing, calibration, all thresholds, selector code and action menu before exposing fresh outcome labels. For learned-representation comparisons, give both predictors the same base features at the same decision point, the same training/calibration corpus and admissible action support. Learned input formats may differ, but numeric precision and missing-value handling must not silently discard fields for one competitor. A real-probe reference starts with the same pre-decision information and then purchases extra measured observations under its explicit charged budget; that is a decision-system comparison, not an information-matched architecture comparison. Report each arm's actual source data, pretraining, tuning, observation access and inference/probe budget rather than claiming identical information when it differs.

An off-the-shelf NCPL checkpoint and a newly trained numerical model do not have identical data or input information. A fair Qwen intervention comparator is an explicitly named regressor trained on the **same intervention corpus and same live features**, alongside any separately labeled published-checkpoint diagnostic. External pretraining is part of model provenance, not an invisible free advantage or a reason to omit the baseline.

## 5. Preregister the ablation matrix

Run mechanism ablations on development data first. E3 contains one frozen model selection claim; other ablations are secondary unless a separate confirmatory registration provides samples and multiplicity control. Do not increase the candidate's search budget by treating unlimited feature variants as free.

| ID | Paired comparison | Information and implementation held fixed | Interpretation if useful |
| --- | --- | --- | --- |
| A1: prediction target | Absolute final-loss model versus paired-advantage model | Same parents, all action/control labels, preprocessing, feature fields, capacity family, fit budget and failure head. Absolute model ranks `predicted_loss(unchanged) - predicted_loss(action)`; neither sees the true terminal control loss online. | Whether the paired target improves decisions, not whether it receives extra control information. |
| A2: joint effects | Additive action model versus additive plus analytic LR×WD features versus flexible interaction encoder | Same state encoder, training support, candidate grid, budget and selector. Include actual LR/WD levels and schedule phase in all variants. | Additional interaction structure beyond known optimizer coupling. A composition test is needed before claiming transfer to unseen pairs. |
| A3: current state | Configuration/action only versus configuration plus current loss/state summaries | Same action labels and remaining budget. Fit every scale statistic on source training data. | Whether live observations help beyond static recipe prediction. |
| A4: history | Current state versus current state plus prefix summary statistics versus temporal encoder | Same observed prefix horizon, telemetry channels and sampling budget; no future values. | Whether temporal ordering adds more than slopes, variability and current values. |
| A5: internal summaries | Scalar curves/configuration versus added gradient, update, weight and optimizer-moment summaries | Same checkpoints and preservation semantics; same logging cost charged. | Whether internal state is useful, not whether weights are fully observed by the predictor. |
| A6: layer representation | Fixed quantiles/pooled summaries versus permutation-invariant per-layer set encoder | Same layer-level measurements; record truncation/padding and parameter counts. | Whether the proposed layer representation adds value across sizes. |
| A7: prediction versus policy | Advantage regressor versus direct action classifier/ranker | Same outcome support, tie rules, failure labels, calibration data and action menu. | Whether predicting a numerical effect is useful for selection. |
| A8: uncertainty | Point selector versus calibrated abstaining selector | Same fitted predictions and failure model; thresholds chosen only from development/calibration groups. Count fallback outcomes. | Benefit and coverage cost of abstention. Ensemble disagreement alone is not calibration. |
| A9: shuffled-state sanity control | Correct state/history versus state/history permuted across unrelated parents within the same registered source cell | Shuffle only within the relevant partition with a fixed RNG, never across train/evaluation boundaries. Keep configuration/action fields and labels fixed; do not match or permute using future outcomes. | Whether the apparent gain actually relies on the claimed state information. Similar performance may indicate static signals dominate; it is not by itself proof of leakage. |

A1 must not restrict the advantage arm to easy parents with successful unchanged continuations while giving the absolute arm a different corpus. Use the same success-support rows for their numerical comparison and the same full branch set for the shared failure task. If unchanged fails, finite paired advantage is unavailable; preserve that status and evaluate the selector through the failure-aware endpoint rather than fabricating a regression target.

Candidate architectures include a small numerical static encoder, a temporal encoder, an optional per-layer set encoder, an action encoder, and an ensemble output for advantage and failure. Each is a hypothesis in the matrix. Do not train the full combination before showing why cheaper representations are inadequate. Complete checkpoint preservation is a property of the experiment; compact predictor inputs remain a potentially incomplete representation of that checkpoint.

## 6. Distinguish new parents, composition and directional transfer

Publish a matrix of parent families, training/development/calibration/evaluation assignments, allowed action labels, and claimed population before fitting. Every checkpoint, branch, telemetry window and augmentation stays with its parent family. Pretraining and retrieval indices obey the same exclusions.

| Evaluation | Training and development exposure | Evaluation menu and claim |
| --- | --- | --- |
| E3 primary: new parent families | Represented workload cells; no evaluation parent, related family or sibling outcome. | Full frozen feasible grid. Claim is generalization to new parents from the registered population. |
| Joint-action composition | Exclude specified joint pairs from **all** fitting, tuning and calibration labels; their LR and WD values appear separately in other actions. Evaluation parents are also disjoint. | Primary composition diagnostic uses held-out pairs plus unchanged, so success cannot be explained by choosing a seen single-control action. Full-menu performance is reported separately. |
| Scale, small → large | Predictor fitting, hyperparameter selection and calibration use only registered source-scale parents. | Target larger scale has new parent families. Reversing the direction is a different experiment. Target-scale label-based calibration changes the claim to adaptation. |
| Domain A → domain B | Source domain only, with frozen metadata encoding and target tokenizer/loss semantics stated. | Report target-domain decisions within target parents; do not compare raw cross-domain loss magnitudes. B → A is separately named and registered. |
| Architecture family X → Y | No Y-family run labels in predictor fitting, development or calibration. | Two sizes of X do not satisfy this test. A target-family calibration allowance must be declared as few-shot adaptation. |

For a concrete composition design, reserve `(0.5,0.5)` and `(2,2)`, train on the other seven actions, and evaluate the three-action menu `{(1,1), (0.5,0.5), (2,2)}` on new parents. This is a proposed split, not a requirement to use those particular pairs. Freeze the pairs before outcomes are inspected and ensure both individual multiplier values are observed in each eligible source cell. Do not choose held-out pairs because they happen to favor the candidate. If all nine labels were already used to design the method, a newly declared holdout on those same data is exploratory; collect fresh or independently locked labels for confirmation.

Broad transfer cannot be inferred from one pooled number combining these populations. Freeze cell weights and direction. Report cell-level coverage, actions, failures and uncertainty. An unsupported optimizer, missing field or out-of-range action must trigger the registered handling rule; do not silently remove difficult cells after evaluation.

## 7. Selection, fallback and the diagnostic oracle

All selectors use the same registered feasible menu and tie preference. The default tie/fallback action is unchanged. Freeze failure-probability thresholds and the minimum-benefit/uncertainty rule using eligible development/calibration groups; no successful-action threshold may be tuned on E3 outcome labels. A predictor failure, invalid output, timeout, unsupported action or abstention takes the fixed fallback and incurs its real inference/probe cost. Log the reason. Do not retrospectively replace the chosen action with a successful branch.

Fallback is not a promise that unchanged will succeed. Its actual outcome participates in the primary score and failure guardrail. Shared failure-aware selection rules should be used when comparing representation/target ablations; a separately learned failure detector or different fallback is an additional system change to disclose.

The **action oracle** chooses the best available fully evaluated outcome within the same menu, checkpoint and horizon, following the registered failure/tie policy. It is an upper-bound diagnostic and cannot be an online baseline: it spends all branch outcomes and sees future validation. If outcomes are missing, report a partial oracle or bounds, not a known optimum. Regret to an oracle over successful branches is undefined when none succeed; keep that event in failure reporting and the primary endpoint.

## 8. Real probes: separate horizon matching from budget matching

A probe baseline should be strong enough to answer whether predicting beats purchasing a little actual evidence. The default protocol is named **`successive_halving_promote`**. Start every probe from the identical complete checkpoint, use matched data/RNG state where feasible, apply the same action semantics, and resume the selected probe rather than retraining it. Use prefix-visible monitoring loss for probe ranking; do not expose the final outcome-validation labels or an offline branch-outcome cache to the selector. Count every discarded probe, evaluation, failed attempt and selection step.

One proposed fixed stage schedule, expressed as fractions of remaining baseline token budget `R`, is:

1. Probe **all nine actions** to `R/64` additional tokens each.
2. Select the best three using the frozen monitoring-loss/trend rule; continue those three to `R/16` additional tokens measured from the original checkpoint.
3. Select one with the same frozen rule and resume it to the permitted terminal point. Failed probes cannot win over successful probes; if no probe is admissible, follow the fixed fallback policy and charge all spent probes. A known algorithmically failed unchanged probe remains a selected failure, not permission to retry it or switch to a milder unregistered action.

This normal-success schedule spends `9R/64 + 3 × (R/16 - R/64) = 9R/32` before final continuation. The winning probe has already completed `R/16`, so discarded work is `7R/32`. These exact fractions require the remaining successful-update count `U` to be divisible by 64, with `R = U × tokens_per_update`. Every actual stage ends after a positive integer number of successful optimizer updates, never in the middle of accumulation or at a fractional token boundary.

Freeze integer stage lengths `u1` and `u2` before running: `1 <= u1 < u2 <= U`, measured from the original fork, with enough reserved budget to finish the planned promotions. If `U < 64`, choose different positive stages in a new registered schedule; do not round the first probe down to zero. If `U` is not divisible by 64, register the rounding rule and actual update counts before outcomes and recompute the ledger. For arbitrary stages, probe work is `9u1 + 3(u2-u1) = 6u1+3u2` updates, discarded work is `6u1+2u2`, and the selected path's terminal length under a total `U`-update work allowance is `U-6u1-2u2`. That last comparison requires `U >= 6u1+3u2`; otherwise the stages already overspend the allowance and must be redesigned before execution. Register tie-breaking, monitoring cadence and handling of insufficient survivors. Do not make all nine actions race to the terminal horizon and call that a cheap probe baseline.

Promotion requires a receipt matching the original parent checkpoint, canonical absolute action relative to the original baseline, immutable baseline schedule/horizon, completed update count, full optimizer/RNG/data state, evaluator contract and saved probe-checkpoint hash. Resume that state without applying the multiplier again: promotion is not a second intervention. Checkpoint/monitoring operations must pass the same RNG-isolation tests as ordinary branches. If the receipt does not match, stop the affected comparison under the integrity policy; do not silently switch to a restart protocol.

There are two distinct comparisons:

| Comparison | Final continuation | Budget interpretation |
| --- | --- | --- |
| Equal terminal training horizon | Resume the winning probe from `R/16` to `R`. | Total continuation work is `39R/32`, versus `R` for direct selection, before monitoring/inference overhead. Report quality and extra cost; this is not equal compute. |
| Equal continuation token-work allowance `R` | After the `9R/32` probes, allocate the remaining `23R/32` to the winning probe, ending it at `25R/32` from the checkpoint. | Selected models finish at different training phases. Evaluate their actual states; do not claim matched final-horizon advantage or silently compress the schedule for the probe arm. |

These formulas assume every planned probe completes and the selected probe is resumable. With failures, cancellation, rounding or a restart fallback, account from actual token-work and enforce the registered cap; do not retain the nominal formula as a fictitious cost.

Token-work is a useful planning proxy, not measured GPU budget. For a measured online-cost comparison, charge probe GPU time, validation/telemetry, selection, predictor inference, checkpoint I/O and fallback/retry policy. Reserve that overhead before allocating remaining training tokens or enforce a common wall/GPU-time stopping rule. Report actual terminal tokens and schedule phase alongside loss. Choose between equal-horizon and equal-cost panels before evaluation; they answer different questions.

The probe schedule, its ranking rule and any allowed alternatives count as development choices. The table above supplies a concrete nine-action successive-halving baseline; it is not a measured optimum. Compare with unchanged, best fixed action and the simple plateau controller as well, because probes need not justify their own cost on every workload.

## 9. Later repeated control and agent comparisons

E2/E3 single-intervention outcomes do not establish performance under repeated decisions. In a separately registered closed-loop experiment, each decision action sets LR/WD relative to the **original baseline policy at the current schedule progress**, not relative to the previous selected multiplier. Selecting `2` twice must not accidentally produce `4×`. Preserve optimizer state and log each applied policy, feasible menu and actual transition.

Define the feasible menu at each decision as the intersection of the registered nominal grid, executor constraints and the comparator-common action set. Rules must be deterministic from then-visible information. A safety exclusion based on future outcomes is forbidden. If methods' trajectories lead to different constraint states, report the resulting menus; do not pretend they still face identical checkpoints. Any arm-specific extra actions require a separately named system comparison.

Collect and evaluate on the states each controller actually reaches. A policy that maximizes predicted advantage can exploit predictor error and generate distribution shift; one-step offline ranking accuracy is insufficient. Freeze decision cadence, horizon, resource caps, calibration-update allowance and fallback. A model update using new labels is adaptation, whose data and cost must be counted.

Agent comparisons come after numerical selectors show useful held-out signal:

| Experiment | Controlled factors | Interpretation |
| --- | --- | --- |
| Offline candidate tape | Record the same agent's proposals from a fixed observed checkpoint, then give identical ordered candidates to agent-only and predictor-assisted rankers. Freeze agent version, prompt, tool access, inference settings and budget. | Isolates the effect of ranking evidence for that candidate set; it does not measure autonomous exploration. |
| Free closed-loop behavior | Same base agent/model, initial prompt, initial checkpoints, tools, action constraints and total budgets. Let proposals and later behavior diverge naturally. | Measures end-to-end system behavior. Do not replay fixed candidates generated from one arm's later state into the other arm after their trajectories diverge. |

Count calls, tokens, latency, tool execution and real training cost in both arms. Freeze the treatment difference: access to predictor outputs and their stated semantics. Additional prompt engineering, extra proposals or extra retries for one arm is a separate intervention. An agent-only failure must follow the same logged fallback/resource rules rather than being manually repaired in one arm.

## 10. Minimum result table

For every executed row in the registration, report:

- Dataset/model/code/checkpoint versions; parent-family counts and cell weights; split and action-support manifest hashes; eligible, attempted, successful, failed and unresolved outcomes.
- Candidate/reference identities, fields and history visible at decision time, training/calibration corpus, tuning allowlist, predictor seeds, actual model capacity and exact fallback/selection rules.
- Primary paired win score and registered uncertainty/bounds, failure-risk difference, and the ordered-testing decision. Label every secondary comparison and any deviation.
- Common-success loss difference and menu-specific regret; harmful-action rate against unchanged; action frequencies; prediction error; abstention/coverage tradeoff and calibration by population. Report unavailable metrics as unavailable rather than filtering their denominator silently.
- Offline collection and model-development cost, deployment cost, terminal token count/schedule phase and measured quality. State both allowed and consumed budgets. Estimate amortization only when measured per-deployment savings are positive.
- All planned but unexecuted comparisons, including Qwen, task-specific dynamics/control models, architecture transfer and agent integration. Their absence limits the claim; it is not evidence that the proposed model wins.

Relevant prior-art distinctions are documented in [the literature map](literature.md) and [the source-backed novelty assessment](../exa-results/novelty-assessment-2026-11-09/assessment.md). The 2019 forecaster and LODE are learned dynamics/control precedents; MetaPB2 transfers historical runs into online control; Adam-PFN supplies a purpose-trained curve surrogate; NCPL learns configuration interactions; NNGPT integrates a trained code-aware continuation predictor with an execution loop. Choose reproduced comparators that match the eventual claim rather than treating all of these different tasks as one leaderboard.
