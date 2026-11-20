# First experiment: predicting the value of training interventions

**Design status: 2026-11-09 proposal, retained for research context.** Collection, baseline fitting, and evaluation are now implemented. Public-log and CPU integration experiments have run; this page's proposed scientific experiment has not. The narrower [GPU proof-of-concept protocol](gpu-poc-runbook.md) governs the initial real-text study and supersedes this page's workload for that run. Its [November 20 execution report](../reports/gpu-2026-11-20/README.md) records the actual GPU study status.

## Question and scope

Can a model trained on controlled checkpoint branches predict which learning-rate and weight-decay intervention will improve a small language model's final validation loss, then improve a coding agent's decisions under a fixed compute budget?

The proposed contribution is transferred, uncertainty-aware intervention selection. Training-dynamics forecasting, adaptive schedules, checkpoint branching, and agentic hyperparameter changes already have substantial prior art. This experiment tests a narrow hypothesis; it does not establish a universal training controller or an ability to evaluate arbitrary code edits.

## Pilot workload

| Dimension | Proposed setting |
| --- | --- |
| Model sizes | Two small language-model sizes; exact architectures and parameter counts to be fixed before collection |
| Data domains | Two distinct text domains with fixed training, validation, and final test partitions |
| Independent trajectories | Eight independently specified configuration/seed trajectories per size–domain cell |
| Parent runs | 2 sizes × 2 domains × 8 trajectories = **32 parents** |
| Branch points | 25%, 50%, and 75% of each parent's prescribed token budget |
| Actions | Learning-rate multiplier × weight-decay multiplier, each in `{0.5, 1, 2}` |
| Branch outcomes | 32 parents × 3 checkpoints × 9 actions = **864 outcomes** |

The 864 outcomes are correlated observations from 32 parents, not 864 independent runs. This is a feasibility pilot. It is too small to support broad transfer claims or a claim to outperform all competing methods.

Profile a few representative continuations before committing to collection. Record measured GPU time, accelerator type, token count, and memory use; do not substitute an assumed runtime for a budget. Later checkpoints are cheaper to continue, so outcome counts alone are not a compute measure.

## Intervention semantics and data collection

Each branch starts from the same complete checkpoint: model weights, optimizer moments, scheduler state, random-number-generator states, data position/order, and mixed-precision scaler state where applicable. Verify that an unchanged resumed branch reproduces the uninterrupted continuation within the documented numerical tolerance.

Use a nonzero baseline weight decay. Apply each multiplier to the baseline policy for the remaining training horizon, preserving the scheduler's progress and the optimizer's accumulated state. Define this behavior explicitly in the runner; changing a scheduler's current learning rate alone must not allow the next scheduler step to undo the intervention.

The `{1, 1}` action means continue unchanged. Each action is applied once and remains in effect through the original terminal token budget. Optimizer resets, data changes, architecture changes, and arbitrary code patches are outside this pilot's action space.

At each parent checkpoint:

1. Save the complete state and the telemetry prefix available at that point.
2. Restore it separately for all nine actions, keeping the continuation data order and random states matched where the training implementation permits.
3. Continue every action to the prescribed terminal horizon; record intermediate telemetry and final validation loss.
4. Retain divergence, numerical failures, and interrupted runs with distinct terminal-status labels. Do not silently drop them or impute a successful final loss.

An unchanged outcome may be reused from an exactly matched parent continuation after resume equivalence is verified; account for that reuse explicitly. Additional continuation seeds can assess stochastic action effects in a later study. A matched branch outcome is evidence for that checkpoint and continuation, not a guarantee over all training randomness.

## Prediction target and representation

For successful continuations, predict action advantage at checkpoint `s`:

```text
advantage(s, a) = final_validation_loss(s, unchanged)
                  - final_validation_loss(s, a)
```

Positive advantage favors the intervention. Train failure prediction separately and report its effect on action selection. Report prediction intervals or ensemble uncertainty, then measure calibration on held-out groups; uncertainty estimates are not assumed to remain calibrated under distribution shift.

Start with the following inputs:

- Static context: architecture and size, optimizer, data-domain descriptors, current configuration, and remaining token budget.
- Recent history: training and validation losses, slopes and variability, learning-rate history, gradient norms, weight norms, update-to-weight ratios, and compact optimizer-state summaries.
- Action: both multipliers, remaining horizon, and explicit state-preservation semantics.

Use per-layer summaries or quantiles when layer counts differ. Fit preprocessing on the source training partition, and normalize a live trajectory using only its observed prefix. Neither future telemetry nor final outcomes may enter the input features.

Begin with gradient-boosted trees and a small ensemble MLP. Add a temporal model only if history contains useful information beyond these baselines. Public passive-run logs can supply context or pretraining data, but cannot replace controlled branch labels for mid-run action effects.

## Splits and leakage controls

Assign parent trajectories to source training, development, and final evaluation groups before fitting predictors. Keep every checkpoint, action branch, telemetry window, and augmentation from a parent in the same group. Keep closely related configuration/seed families together where their shared construction would otherwise make evaluation trivial.

Use development groups for feature choices, model selection, calibration, and decision thresholds. Freeze these choices before final evaluation. For external corpora, track provenance and group related runs by original experiment/source so near-duplicates cannot cross development and evaluation boundaries.

Report distinct evaluations rather than one pooled score:

- **New parent trajectories:** held-out configurations/seeds within represented size–domain cells.
- **Held-out scale:** fit on the smaller size and evaluate on the larger size, with a separate development allocation.
- **Held-out data domain:** fit on one domain and evaluate on the other; reverse the direction as a separate experiment.
- **Held-out joint actions:** reserve selected multiplier pairs while exposing their individual component values during training. This tests combinations, not entirely unseen action types.
- **Held-out architecture:** a later confirmatory dataset with a genuinely different architecture family. Two sizes of one family do not establish this result.

With only 32 parents, the transfer evaluations are diagnostic and may be underpowered. Report parent-group uncertainty and per-cell results. Keep the final language-model test partition separate from the validation metrics used to select interventions.

## Comparisons

Use the same admissible action menu and observation access wherever applicable:

| Comparator | Question it answers |
| --- | --- |
| Continue unchanged; tuned standard schedule | Does intervention improve an already reasonable training recipe? |
| Random action; simple plateau controller | Is the learned decision better than inexpensive control? |
| Nearest-neighbor retrieval of prior branch outcomes | Is learning a predictor better than reusing similar cases? |
| Direct policy predicting the preferred action | Is explicit advantage prediction necessary? |
| Absolute final-loss predictor | Does the matched advantage target improve action ranking? |
| Configuration-only and scalar-curve-only predictors | Do internal telemetry and history add value? |
| Task-specific dynamics model; suitable PB2-style controller | Does transfer improve on learning/control for the current task? |
| Real short continuation probes | Is prediction better than spending the same budget on actual evidence? |
| Same coding agent, with and without the predictor | Does the proposed intermediate model cause the system-level improvement? |
| Oracle best fully executed branch | How much room remains within this action menu? |

For the agent comparison, hold the base agent, prompt, candidate proposals, tool access, action menu, and budget fixed. Let the predictor change the ranking/selection evidence. Only integrate the agent after the offline action-ranking test works.

## Metrics, compute accounting, and decision gates

The primary offline metric is **final-horizon action regret**: the chosen action's final validation loss minus the best successful action's loss at the same checkpoint. Specify a failure-aware selection rule before evaluation, and report failures separately rather than hiding them in a loss average. Also report pairwise action accuracy, frequency of harmful interventions versus unchanged training, failure prediction, and interval coverage.

Short-horizon forecast error is a diagnostic, not the success criterion. An action can improve early loss and worsen the eventual result. Test the selected actions in real closed-loop training, where successive decisions can produce states absent from the collection policy.

Compare systems under equal measured online GPU budgets, including real probes, abandoned branches, retries, and predictor overhead. Report agent inference cost separately. Also disclose the offline corpus and predictor-training cost, total end-to-end cost, and the number of deployments needed to amortize that investment.

**Provisional engineering target, not a result:** at least 10% lower online GPU cost to reach a prespecified validation-loss target on held-out workloads, without a higher training-failure rate. Fix the target, failure criterion, and uncertainty analysis before running the final comparison; do not select a convenient target afterward.

Stop expansion if the simple predictor cannot improve held-out final-horizon regret over unchanged training and cheap controllers. Investigate missing state, action coverage, horizon mismatch, and distribution shift first. If the pilot succeeds, enlarge the independent-parent corpus, evaluate architecture transfer, and only then expand the intervention space.

## Closest primary references

- [Forecasting Deep Learning Dynamics with Applications to Hyperparameter Tuning (2019)](https://openreview.net/pdf?id=ByxHJeBYDB): forecasts continuation from training history and hyperparameter schedules; learns tuning policies using the forecaster.
- [Dynamics of Learning: Generative Schedules from Latent ODEs (2025)](https://arxiv.org/html/2509.23052v1): learns training dynamics from prior runs to generate adaptive learning-rate schedules.
- [Meta-learning Population-based Methods for Reinforcement Learning (2025)](https://openreview.net/forum?id=d9htascfP8): transfers prior-run information into population-based hyperparameter control.
- [Tune My Adam, Please! / Adam-PFN (2025)](https://arxiv.org/html/2508.19733): learns a partial-curve/configuration surrogate from real TaskSet runs for freeze-thaw optimization.
- [Configuration-to-Performance Scaling Law with Neural Ansatz / NCPL (2026)](https://arxiv.org/html/2602.10300): predicts loss from training configurations using public pretraining logs; filtered failures limit its use for failure modeling.
- [LLMZero (2026)](https://arxiv.org/html/2606.18388): agentic checkpoint-tree search with coordinated hyperparameter changes; its weight-only resume semantics differ from this pilot's complete-state branches.
