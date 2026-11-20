# Experiments for predicting the value of training interventions

> Implementation update: the public-log pipeline, predictor baselines, and controlled branch collector now exist. CPU experiments have run. The [bounded GPU proof of concept](gpu-poc-runbook.md) is an exploratory engineering study, separate from the staged protocol described here; its [November 20 execution record](../reports/gpu-2026-11-20/README.md) records actual GPU access, validation, and run status. Its larger number of correlated branches does not satisfy the independent-family or power requirements below. The [initial proposal](initial-experiment-proposal.md) is retained as a historical design record.

**Protocol design: November 10, 2026. Status: proposed, not executed under this staged protocol.** The implementation and CPU results noted above are separate engineering work; E2–E5 have not been completed. The protocol validator checks design consistency; it does not run experiments. Model/data revisions, hardware, resource caps, and confirmatory sample sizes for this protocol remain unresolved until profiling and registration.

The goal is a convincing experiment affordable with a few GPUs: can a predictor trained on prior interventions choose useful changes to an ongoing language-model training run? The eventual claim concerns better decisions and lower total compute.

## Protocol map

| Document | Authoritative scope |
| --- | --- |
| This plan | Experiment sequence, claims, resource gates, and registration workflow |
| [Branching protocol](branching-protocol.md) | Checkpoint state, actions, data partitions, lineage, terminal statuses, and accounting |
| [Statistical analysis](statistical-analysis.md) | Estimands, independent units, uncertainty, power, missing outcomes, and decision rules |
| [Baselines and ablations](baselines-and-ablations.md) | Benchmark fidelity, matched comparisons, tuning, ablations, and probes |
| [Study template](../protocols/study-template.json) | Pilot grid/arithmetic and unresolved registration fields |
| [Research assessment](../exa-results/novelty-assessment-2026-11-09/assessment.md) | Prior-art boundaries and inspected evidence through November 9 |

These documents form one protocol. Before collection, freeze mutually consistent document, recipe, split, analysis-code, and runtime versions. A contradiction blocks that stage until resolved. Later changes create a new version and a deviations record; they do not retroactively change the registered evaluation.

## Scientific questions

The primary hypothesis is that a frozen predictor chooses better one-time learning-rate/weight-decay interventions on new parent trajectories than a strong development-selected controller and unchanged training. Additional questions concern optimizer-state information, joint-action composition, transfer, and repeated control. Each needs its own comparison.

For successful matched continuations:

    advantage(s, a) = terminal_outcome_loss(s, unchanged)
                      - terminal_outcome_loss(s, a)
    interaction(s, A, B) = advantage(s, A+B)
                           - advantage(s, A) - advantage(s, B)

The endpoint is the original terminal token budget, not an early minimum selected after observing curves. If unchanged training fails, finite paired advantage is undefined. If all actions fail, successful-action oracle regret is undefined. Those cases remain in failure-aware analyses; never impute a successful finite loss.

Learning-rate and weight-decay interactions already have mathematical and empirical precedents. AdamW's decay contribution depends on their product. Compare learned interaction models with that explicit product and horizon features. Full-state branching or a purpose-trained Transformer does not itself establish novelty.

## Experiment sequence

| ID | Purpose | Design | Gate before further expense |
| --- | --- | --- | --- |
| E0 | Correctness and profiling | Tiny deterministic workload, followed by representative small-LM continuations on intended hardware | Restore equivalence, sibling isolation, action persistence, evaluation purity, recovery, and accounting pass; resource measurements recorded |
| E1 | Public-data reproduction | NCPL grouped splits and source-specific targets; optional full LCBench/TaskSet/PD1 when addressing a defined question | Reproduction differences explained, leakage audited, competitive cheap predictor established |
| E2 | Engineering and signal pilot | 8 parents, one model size/domain, midpoint checkpoint, 9 actions; 72 planned outcome slots | Labels are trustworthy and action separation justifies more independent families; no confirmatory or transfer claim |
| E3 | Prospective one-decision confirmation | Frozen candidate/comparators, fresh sealed independent families, one midpoint decision, same action menu and terminal horizon | Registered primary comparison and reliability guardrail pass with all unresolved outcomes and costs disclosed |
| E4 | One specified transfer challenge | Joint-action, domain, or scale holdout with dedicated source/target allocation; architecture transfer requires a different family | That named transfer hypothesis passes its separately frozen analysis |
| E5 | Closed-loop and system evaluation | Repeated decisions in fresh training under measured resource caps; agent comparison only afterward | Prospective quality/cost evidence includes probes, overhead, failures, and corpus amortization |

E0 and E1 can proceed independently once their own inputs are specified. E3–E5 are gated proposals, not a commitment to run every experiment. If the affordable sample cannot answer a question, report an exploratory result or narrow the claim before spending. Do not weaken the test afterward.

## E0 correctness and resource profiling

Implement the acceptance checks in the [branching protocol](branching-protocol.md). Exercise interruptions, branch ordering, persistent multipliers across scheduler steps, and evaluation calls inserted between updates. Compare optimizer/scheduler/RNG/data state as well as weights; matching loss alone is insufficient.

Start with an exactly reproducible CPU smoke workload, then test the actual accelerator/runtime. Freeze accelerator tolerances from independent no-change replays before intervention outcomes are inspected. Do not widen tolerances to accommodate an interesting result. Define overflow, retry, optimizer-update, and token counters consistently.

Profile unchanged and extreme-grid continuations. Record accelerator model/count, precision, runtime/kernel versions, throughput, peak memory, checkpoint size, evaluation/I/O time, billed time, and price basis. Separate startup/JIT/warmup overhead. Repeat enough to characterize timing variation and record the conservative provisioning estimate and its basis. Outcome count is not a GPU-hour budget.

## E2 fixed pilot

| Dimension | Proposed value |
| --- | --- |
| Workload | One small decoder-only LM and one text domain; exact immutable recipe selected after E0 |
| Parents | 8 trajectories with explicit recipe-family and seed identities |
| Checkpoint | 50% of an even successful-optimizer-update horizon; fixed effective tokens per update |
| Actions | Cartesian product of LR and weight-decay multipliers, each in {0.5, 1, 2} |
| Control | (1, 1), continuing unchanged with complete state preserved |
| Planned outcome slots | 8 × 1 × 9 = 72, including failure or censored slots |
| Default execution | Complete unchanged parent while saving midpoint; fork 8 changed actions and reuse only a verified eligible unchanged outcome |
| Permitted use | Engineering, development, noise assessment, and confirmatory planning |

Eight seed trajectories are not necessarily eight independent recipe families. Checkpoints, branches, repeats, windows, and augmentation do not add independent parents. Pre-checkpoint failures remain in the planned launch cohort with incurred cost; do not silently replace them. The one-decision estimand conditions on reaching an eligible checkpoint, with launch-to-checkpoint failures reported separately.

Use fixed cheap predictor recipes or family-grouped cross-validation for exploratory diagnostics. Tuning requires inner groups; outer reported predictions cannot train on their labels. When too few groups exist, use fixed recipes and descriptive held-parent predictions. Subsequent decisions may use all pilot outcomes, so no pilot parent can become an untouched E3 test case.

A small preselected repeat panel checks label noise: repeat unchanged and selected extreme/joint actions using new continuation seeds matched across actions. Register membership before action outcomes. Repeats remain clustered within parent and cost extra. Additional failure-driven diagnosis is exploratory. If action differences are below repeat noise, improve measurement or reconsider the horizon before fitting a larger model.

## Budget and scheduling

For complete unchanged parents with eligible controls reused:

    E2 work = 8 × [1 + (9 - 1) × (1 - 0.5)] = 40 parent equivalents
    Previous expanded design = 32 × [1 + 8 × (0.75 + 0.50 + 0.25)]
                             = 416 parent equivalents

These are normalized token-work estimates, not GPU hours. If all nine continuations are rerun after completed parents, E2 costs 44 equivalents. Prefix-only execution followed by nine forks also costs 40, but is a different recorded route; its uninterrupted validation work is additional. Evaluation, repeat seeds, I/O, predictor fitting/tuning, probes, aborted work, and retries all add cost.

Before scheduling, bind hard GPU-hour and currency caps, hardware/rate basis, an uncertainty/recovery reserve, retry limits, and tuning allowances. Prioritize E0–E2 before extra scales, architectures, or larger predictors. Missing caps block scheduling. This protocol grants no GPU allocation.

Reserve projected remaining cost for an entire balanced comparison block before starting it; reconcile actual costs after each job. Randomize action order independently of expected quality. Stop before the cap instead of quietly keeping only promising actions. Budget-exhausted blocks are incomplete observations, not algorithmic failures. Report provider billing separately from active device time, including idle reservations and failed launches.

## Data and information boundaries

Use disjoint LM data for optimization training, online control-validation telemetry, terminal outcome-validation labels, and final audit testing. Pin tokenizer, dataset revisions, filtering/deduplication, document splits, and packing/order policy. Deduplicate across partitions and group related provenance when near-duplicate leakage is possible.

Inputs contain only allowed static context, observations available by the decision timestamp, remaining budget, and action semantics. Exclude future telemetry, terminal outcomes, completed-run extrema, later action results, and outcome-encoding identifiers. An unchanged parent may finish before branch labeling, but its future observations remain hidden from decision-time features and policy selection.

Training, development selection, calibration, and final evaluation use disjoint family groups. Fit preprocessing, imputation, feature selection, encoders, retrieval indices, and failure models under those boundaries. Public pretraining corpora must be checked for source-family overlap. Missing telemetry cannot be replaced with a later-checkpoint measurement.

Terminal outcome validation is the scientific decision endpoint. Access the final audit test only after policies and analysis are locked, for the selected policies/controls under the registered plan. Test scores must not choose actions, stopping points, predictors, or revised claims.

## E3 registration and inference

Freeze one predictor, the strongest eligible development comparator, unchanged control, and a common menu. Register the target population, construction/sampling of independent recipe families, one primary parent per family, source training/development/calibration allocation, and fresh sealed test allocation. Extra seeds measure within-family variation; they do not inflate the primary independent sample.

The primary endpoint is a **failure-aware paired win score**. Success beats an algorithmic or preregistered action-induced resource failure. Among successful pairs, lower terminal outcome loss wins outside a predeclared practical/numerical tie threshold. Ties receive half a win. Infrastructure interruptions and study-budget exhaustion remain unresolved with explicit identification bounds; integrity-invalid blocks cannot support a claim. This prevents a survivor-only headline score from rewarding a controller that fails on difficult cases.

The [statistical protocol](statistical-analysis.md) defines exact confidence bounds, ordered comparisons, and the failure-risk guardrail. Oracle regret, paired loss advantage, harmful-intervention frequency, calibration, and subgroup results remain mandatory secondary diagnostics with support/denominators stated. The fully executed action oracle is a diagnostic bound with unavailable future information, never a deployable baseline.

Choose sample size with conservative power/sensitivity analysis using development data, including effect shrinkage, ties, family dependence, checkpoint eligibility, missingness, and rare failures. Freeze the planned launch-family count and endpoint before opening test outcomes. The one-decision analysis uses the designated primary parents that reach the checkpoint; report all launch failures separately and never replace them to obtain a favorable eligible cohort. Unknown eligibility needs the registered treatment in the statistical protocol. Eight pilot parents do not establish power. If the reliability margin requires more families than the budget permits, leave that claim inconclusive.

Registration binds protocol/code hashes, dataset/tokenizer/runtime/recipe/split manifests, primary-parent allocations, seeds, practical/tie/reliability margins, failures, selection/calibration methods, tuning allowance, cost caps, power analysis, and final analysis-code hash. Unresolved template values stay null. Structural validation is necessary but does not inspect the actual referenced artifacts or certify scientific validity.

## E4 transfer and E5 repeated control

Choose one E4 shift first. For joint-action holdout, remove designated pairs from every supervised source/development/calibration route used by that predictor, retain component values in other pairs, and keep parent families disjoint. For domain/scale transfer, use explicit source-only selection/calibration. Target-label adaptation becomes a separate few-shot experiment with its labels and cost counted. Two sizes of one family do not establish architecture transfer.

E5 needs new prospective collection because repeated decisions create states absent from single-change branches. Subsequent multipliers set policy relative to the original baseline schedule rather than silently compounding earlier interventions. Apply changes from the current update onward, preserving current optimizer state. Freeze cadence, allowed history/actions, probes, and remaining budget. Compare real complete controller trajectories; do not stitch favorable oracle branches into a fictitious run.

Separate equal-terminal-token comparisons from equal-measured-cost comparisons. The specified successive-halving probe baseline promotes the chosen probe's complete state; a discard-and-restore variant is a separately named ablation. Charge every discarded probe and all measurement overhead in fixed-horizon tests, and debit them from the cap in budgeted tests. Predictor inference/tuning is also charged. Prespecify quality target and evaluation cadence; target misses cannot disappear from a fast-successes-only time average.

Only then integrate a coding agent. Fixed-candidate offline ranking isolates the critic; online policies may diverge and generate different proposals. Keep agent version, prompt, tools, resource limits, and evaluation fixed. Do not assume identical online candidate lists after divergence. The baseline protocol distinguishes these experiments.

## Stopping and reporting

Stop or redesign if restoration fails, unchanged output depends on sibling order, labels leak future information, action variation is below noise, or the affordable sample cannot answer the registered question. Larger predictors are not the default response to a weak signal.

Release compact configuration/lineage/split manifests, permitted derived telemetry, terminal-status counts, resource ledgers, pre-outcome predictions, analysis code, and deviations. Respect data licenses. Keep credentials, raw datasets, checkpoints, and bulky artifacts outside Git. Report negative results and exploratory iterations.

The strongest eventual claim is improved intervention decisions and compute efficiency on a stated held-out population. A 10% deployment-cost saving can be a preregistered practical target. It is not a result or proof of amortized savings until offline collection, predictor training, and tuning costs are included.
