# What the TD Model experiments established and what to test next

Analysis date: November 22, 2026. Measured experiments: November 19–20. This is a retrospective review of exposed results, not a new held-out evaluation. Reproduce the numerical audit with `python3 scripts/review_results.py`; add `--plot` for the optional Matplotlib figure. [analysis.json](analysis.json) contains all 96 public-task summaries, all NCPL and synthetic candidates, all 96 GPU decision points, and source hashes.

Subsequent clarification: the user's primary goal is generalized long-horizon forecasting, rather than checkpoint action selection. The measurements below remain valid; the intervention-focused next-experiment sequence is historical. Use the [forecasting research and proposal](../forecasting-research-2026-11-22/README.md) for the current direction.

**Configuration and early training history predict observed endpoints in the public logs. The GPU study exercised controlled interventions successfully, but offered zero room for a contextual policy to beat a fixed rule: 2× learning rate won everywhere.** This supports further investigation, but does not establish a reusable intervention predictor, hyperparameter-interaction discovery, or compute savings.

![Measured intervention benefits and public-log forecasting ablations](overview.png)

## What ran

| Experiment | Actual evidence | Supported conclusion |
| --- | --- | --- |
| Public corpus | 247,153 metric trajectories, 17,784,969 curve points, 123,386 grouping units; 96 tasks and 16 recipe families | A substantial observed-run corpus exists. Records, points, groups, and independent training runs are different counts. |
| Configuration baselines | 288 models: dummy, ridge, and boosted tree per task | Configurations predict outcomes in many source-specific tasks. This is not one shared model. |
| NCPL ablation | 30 models; configuration, prefix, and combined inputs; five model types on two tasks | Early observations improve some same-family predictors beyond configuration alone. |
| Synthetic benefit smoke | 36 branches, 12 models, 2 held-out groups | The collection-to-prediction path works on a tiny fixture. No scientific transfer claim follows. |
| Real GPU POC | 48 parents, 288 successful branches, 12 LR/WD settings, two sizes, two seeds per setting/size, two checkpoints | Action effects are measurable, but every decision has the same winning action. |
| Correctness and preservation | CUDA restoration/isolation receipts, complete outcomes, frozen predictions, saved checkpoints | Infrastructure is usable for another bounded study; correctness is not predictor superiority. |

The active public corpus uses NCPL, Delphi, PD1, and LCBench. TaskSet, Pythia, OLMo, and other catalog entries are not additional collected sources here. Public models are separate task-specific fits. The GPU predictors were separately fitted on **96 branch rows from eight small-model recipe groups**; they were not pretrained on the 247,153 public trajectories.

## What the public results show

The following compares the validation-selected model to a training-mean dummy on held-out MAE. Ratios are computed within tasks before taking the median; incompatible loss and accuracy units are not pooled.

| Source | Tasks | Test-MAE wins over dummy | Median relative MAE reduction |
| --- | ---: | ---: | ---: |
| LCBench | 70 | 70 | 75.7% |
| PD1 | 22 | 19; 2 ties, 1 loss | 84.2% |
| Delphi ladder | 1 | 1 | 79.2% |
| Delphi hyperparameter sweep | 1 | 1 | 0.7% |
| NCPL Marin | 1 | 1 | 89.8% |
| NCPL StepLaw | 1 | 1 | 92.8% |

That is 93/96 wins against a weak comparator. Seventy tasks are LCBench, and multiple metrics can share source runs: this is not 96 independent replications or evidence of general-purpose transfer. The weak Delphi hyperparameter result is a useful counterexample to a blanket success claim.

The more informative result is the common-cohort NCPL ablation:

| Task and same model family | Configuration MAE | History MAE | Configuration + history MAE | Reduction vs configuration |
| --- | ---: | ---: | ---: | ---: |
| Marin, boosted tree | 0.013439 | 0.017668 | 0.009604 | 28.5% |
| StepLaw, MLP ensemble | 0.008729 | 0.030057 | 0.006738 | 22.8% |

The losses differ: Marin C4 evaluation loss and StepLaw smoothed training loss. Inputs use observations through 25% of the queried endpoint horizon. Each row uses the model family selected on validation, with that family held fixed for the feature comparison. Equal group weighting instead of row weighting gives reductions of **28.2% and 14.8%**, respectively. These are descriptive ablations, not pre-registered paired significance claims.

Combined information beats either source alone in these comparisons. The selected models achieve comparable-horizon pairwise accuracy of 93.4% on Marin and 98.5% on StepLaw. This supports recipe/continuation forecasting. It supplies neither controlled intervention labels nor a comparison with the original NCPL model on its published splits. No Qwen, TabPFN, or ICICLE effectiveness comparison ran here; ICICLE had an inference smoke check.

### A material public-data caveat

The corpus retains 14,534 explicitly failed metric records and excludes them from successful-outcome regression. Nevertheless, some PD1 records labeled `completed` have huge finite cross-entropy endpoints:

- SVHN: test median 0.336, maximum about **1.379 trillion**. One record accounts for approximately **99.9999915%** of the selected model's absolute error on that task.
- CIFAR-100: test median 1.787, maximum about **153 million**. The largest error contributes **98.23%** of total absolute error.
- CIFAR-10: the selected dummy has test MAE about **10.08 billion**, despite a test median target near 0.505. The training-mean baseline is itself enormous; this does not establish ordinary-run forecasting quality.

The adapter preserves source completion status and checks finiteness, so a finite exploding loss can remain `completed`. These are numerical pathologies, not proof of corrupt data or permission to silently relabel/delete records. Preserve source status and audit a separate stability label using development-defined rules. Report ordinary-run error, tails, and stability/failure prediction separately. Do not choose exclusions after inspecting final test performance. Neither these records nor the varying interval coverage support a broad calibrated-failure claim.

## Why the GPU predictor did not beat the fixed baseline

### The fixed baseline already achieved the best observed decision

The experiment used byte-level WikiText-2, AdamW, 0.892M- and 3.356M-parameter Transformers, and 1,000 updates. Each full parent processes 2,048,000 byte-token positions, including repeated samples. At updates 300 and 600, branches multiply the remaining LR schedule by 0.5, 1, or 2; the WD multiplier stays one.

The raw results have the strict ordering **2× better than unchanged better than 0.5× at all 96 decision points**—including training, validation, and all 56 held-out decisions. Across the full set, 2× improves loss by 0.00585–0.15399 nats/byte.

The constant action was selected from training outcomes. It then matched the best executed action at every test decision:

`regret(constant 2×) = loss(constant 2×) - min(loss of executed actions) = 0`.

No model can beat zero empirical regret in this menu. The combined tree, configuration tree, and retrieval model all chose the same action. This is exact for the measured outcomes, not proof that 2× is optimal among untested rates or future workloads.

| Held-out cohort | Recipe groups | Decisions | Mean benefit vs unchanged, nats/byte | Tree regret | Fixed 2× regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small, unseen recipes | 2 | 8 | 0.03518 | 0 | 0 |
| Large, source-training recipes | 8 | 32 | 0.06154 | 0 | 0 |
| Large, source-validation recipes | 2 | 8 | 0.09825 | 0 | 0 |
| Large, unseen recipes | 2 | 8 | 0.02760 | 0 | 0 |

All learned candidates tied on validation regret and harm. The prescribed MAE tie-break selected the combined tree: 0.005357, compared with 0.006922 for the configuration tree and 0.006193 for retrieval. A better numerical forecast did not change the action.

History was not uniformly better for benefit estimation. On large, fully unseen recipes, combined-tree MAE was **0.01815**, versus **0.01330** for the configuration tree; other cohorts favored the combined model. Two unseen recipe groups do not establish general scale-transfer behavior. Fitting used only the small size, and preprocessing removes constant training features, including size metadata. The predictor therefore did not learn a scale-response law from multiple training scales.

### Effects vary in magnitude, but not in the winning action

| Size | Mean 2× benefit from step 300 | Mean 2× benefit from step 600 |
| --- | ---: | ---: |
| Small | 0.04729 | 0.02179 |
| Large | 0.08173 | 0.04228 |

Earlier changes have more time to act; effect sizes also differ across sizes. These are potentially useful numerical relationships, but they do not alter action choice. Cross-recipe comparisons are not clean causal decompositions of individual hyperparameters: recipe settings also have different seed assignments.

**A plausible mechanism** is that this short horizon and schedule put the sampled states in a region where a larger remaining LR improved progress. A better fixed schedule from initialization, longer horizons, and near-convergence regimes were not compared, so that explanation is unproven. The result does not imply that doubling LR is generally good, nor that predictor capacity was the limiting factor.

The development gate checked detectable action effects: at one checkpoint, three continuation seeds gave 2× benefit 0.00963 with SD 0.00135 and consistent signs. It did not check whether different states favor different actions. The next gate needs both repeatable effects and contextual decision headroom.

### Important hypotheses remain untested

- **Hyperparameter interactions:** parents had different baseline WD values, but no branch changed WD. There are no within-state joint LR/WD changes, batch-size changes, or momentum changes.
- **Rich state:** full optimizer state was saved for resumption. Actual predictor telemetry only contains train loss, gradient norm, weight norm, and LR. Update norms, update-to-weight ratios, optimizer-moment summaries, and per-layer features are absent.
- **Reusable pretraining:** the intervention trees used eight recipe groups, separately from public-log models. More correlated rows from those parents would not add independent workload diversity.
- **Failure prediction:** all 288 branches completed, so this study cannot validate a failure classifier.
- **Generalization and efficiency:** one domain and architecture family, no online controller, real-probe comparator, or agent experiment. Two sizes alone do not establish broad transfer.

Profiling and collection consumed 7,788.66 seconds (2.164 hours) of orchestrator wall time. This excludes setup, CPU evaluation, transfers, packaging, and idle allocation; it is not device-active compute or a provider bill. No compute-saving result was measured.

## Experiments to do next

These are development proposals, not a new GPU launch authorization or a replacement for the repository's confirmation requirements. Existing test outcomes are now exposed development evidence.

### 1. Test whether context can improve the decision

Use one scale/domain first. Tune a reasonable baseline schedule on development runs, then screen conservative, near-tuned, and upper-stable LR regimes at the current and a longer horizon. A 4,000-update horizon is an illustrative candidate to profile, not an approved resource allocation. Compare against a better fixed schedule from initialization as well as a post-checkpoint fixed action.

One small design is **3 recipe regimes × 2 horizons × 2 seeds = 12 parents**, branched at 25%, 50%, and 75% into the existing three actions: **108 outcomes**. These remain six recipe/horizon settings with supporting seeds. Specify actual LR values and compute caps after profiling. Add three matched continuation seeds on several preselected checkpoint/action comparisons to assess ranking noise; those repetitions cost extra.

The gate is **repeatable, practically meaningful oracle advantage over the training-selected best fixed action** on development groups. Check winner variation, whole-family regret, and consistency under repeats. Freeze a practical loss tolerance from numerical precision and repeat noise before larger collection. Do not cherry-pick balanced action winners or weaken the baseline. If a fixed rule remains adequate for the intended population, report that and prioritize forecasting, or broaden the workload for a substantive reason.

### 2. Measure LR and weight-decay interactions directly

After the screen finds contextual headroom, use the full nine-action grid `{0.5, 1, 2} LR × {0.5, 1, 2} WD`. Compute within each matched checkpoint:

`interaction = benefit(joint) - benefit(LR-only) - benefit(WD-only)`.

PyTorch AdamW's direct decay term is `-LR × WD × weights`. Even the original LR-only multiplier therefore changes per-step shrinkage with WD fixed. Compare against explicit LR×WD and integrated-schedule features. Compensating pairs `(2, 0.5)` and `(0.5, 2)` keep that direct decay coefficient fixed relative to unchanged; they do not hold the full training trajectory fixed. [PyTorch 2.8 AdamW algorithm](https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html).

Compare additive, explicit-coupling, and flexible-interaction models with identical data. For later composition evaluation, reserve selected joint pairs from fitting, tuning, and calibration, then test on new parent families. Require effects beyond continuation noise. Rediscovering AdamW's known product dependence is not a novelty claim.

### 3. Establish the value of state before increasing model capacity

Log inexpensive update-to-weight and optimizer-moment summaries in new runs, with per-layer quantiles only if their value justifies logging cost. Compare the same branches and training budget using:

1. Fixed action, tuned fixed training schedule, and simple schedule/plateau rules.
2. Configuration + action + remaining budget.
3. Those features plus current loss and recent slopes.
4. Those features plus the measured internal-state summaries.
5. An exploratory sanity control shuffling state across unrelated parents within the same registered cell and partition, preserving configuration/action fields.

Start with trees and a small MLP. A temporal model is a later capacity comparison after summaries establish signal. Select on final-horizon regret, harmful choices, failures, and family-weighted paired effects; retain MAE and ranking as diagnostics. Richer features are a hypothesis, not a guaranteed cure.

### 4. Pursue shared forecasting separately

The public results justify a shared numeric forecasting model across compatible language-model logs. Audit PD1 stability and tail semantics first. Compare a shared model with task-specific trees, MLPs, retrieval, and applicable released predictors under matched protocols. Keep source/loss identity explicit: Marin evaluation loss and StepLaw training loss are not interchangeable labels.

Hold out recipe families, then sizes, including their provenance from pretraining. Test pretrained versus from-scratch predictors on the same new intervention corpus before claiming public-log transfer to control. A forecasting component can be useful even when this three-action policy does not need context. Partial-curve allocation has established precedents and needs appropriate comparators. [Freeze-Thaw Bayesian Optimization](https://arxiv.org/abs/1406.3896).

### 5. Confirm on fresh families, then test online savings

Freeze the policy and strongest development-selected baseline before collecting sealed new parent families. Determine independent-family counts through pilot-based power/precision planning and measured cost, not branch counts. Keep the present 288 outcomes in the development record. Treat scale, domain, action-combination, and architecture transfer as separate claims.

Only after contextual selection works, compare the same controller or research agent with and without the predictor, and with short real probes. Count discarded probes, failures, inference, logging, checkpoint I/O, and offline corpus/model costs. Require better quality at matched total compute or lower compute to a fixed quality target. Offline ranking alone is not that experiment.

## Audit coverage

Local validation passed 130 pytest tests and 4 subtests, with 10 skips; all 35
unittests and protocol structural checks passed. Local PyTorch is absent, so
these checks do not repeat the original CUDA validation. The figure was
visually inspected. [validation.json](validation.json) records the environment
and checks actually performed.

The script recalculated MAE from **all 330 saved public/NCPL/synthetic prediction files**, checked their model hashes, reconstructed all 96 GPU decision groups, reconciled frozen test predictions with cohort MAE, checked control references and sibling observation equality, and matched current training/evaluation code hashes to the frozen GPU protocol. It also checked all 48 archived per-parent CUDA fixture verification receipts. These checks audit saved evidence; they do not rerun CUDA restoration.

See [analysis.json](analysis.json) for exact outputs and source hashes. Original evidence: [GPU execution report](../gpu-2026-11-20/README.md), [public report index](../cloud-2026-11-19/index.json), [corpus snapshot](../../catalog/collected_snapshot.json), [baseline features](../../tdmodel/baselines.py), [branch telemetry](../../tdmodel/branching.py), and [fixed evaluator](../../tdmodel/poc_evaluation.py). The immutable raw snapshot remains `gpu-poc-2026-11-20`; this review adds compact reports without replacing its data.
