# Building a reusable model of neural training

Research date: November 19, 2026. This updates the November 9 literature map with recent work and a concrete development proposal. The intended product is a predictive model used by independent autoresearch systems. Those systems supply proposals and execution; this component predicts outcomes and uncertainty.

**Conclusion:** A useful predictor for a bounded family of recipes is feasible with public data and relatively small models. General prediction of arbitrary training-code changes across architectures, datasets and long horizons remains an open research goal. The first investment should be in a reliable dataset, strong numerical baselines and decision-level evaluation. A large language-model backbone is one option, not a prerequisite.

External performance claims below are author-reported. The only execution performed for this update is an ICICLE CPU inference smoke check; no training-effectiveness result has been reproduced.

## What the newest work changes

| Work and date | Evidence relevant to this project | Boundary and build implication |
| --- | --- | --- |
| [ICICLE](https://arxiv.org/abs/2611.24469), November 18, 2026 | A 1.28M-parameter predictor uses a set encoder for variable hyperparameters and synthetic curve training. [MIT code and weights](https://github.com/lauritsf/icicle) include standalone ONNX inference and Ray integration. | Predicts continuation and allocates budget among configurations. Its comparisons use benchmark-table replay; they do not establish live LLM intervention savings. Use it as an immediately available baseline. |
| [Meta Models](https://arxiv.org/html/2610.37001), October 27, 2026 | Frozen TabPFN on numeric run records matches or exceeds a fine-tuned LLM predictor in several tested settings. | Generalization to familiar recipes at larger scales is different from unseen recipes. Code was promised upon acceptance rather than verified released. Reproduce numeric baselines before paying for LLM fine-tuning. |
| [Neural Neural Scaling Laws](https://arxiv.org/html/2601.19831v3), revised October 28, 2026 | NeuNeu combines token-level validation information with observed task-accuracy histories to forecast downstream performance. | Useful evidence for richer capability targets. It forecasts observed trajectories; it does not establish the effects of arbitrary future interventions. |
| [L-State](https://arxiv.org/html/2609.08618v1), September 2026 | Short standardized training probes expose checkpoint response information beyond current capability. | Experiments use rank-4 LoRA and eight-step episodes, with fresh optimizer moments. Four probes cost four target-episode equivalents; nearest-state retrieval remains a strong action-regret baseline. Long full-state continuation remains unproven. |
| [Effective Learning Rate](https://arxiv.org/abs/2608.24814), August 25, 2026 | Parameter norms and learning rate jointly explain tested loss dynamics; normalized coordinates improve fitted-law transfer. | Motivates state features and residual baselines. Normalization and timescale affect the result; do not assume a universal invariant. |
| [TuneAhead](https://arxiv.org/html/2606.17660), June 2026 | LightGBM uses dataset descriptors and a standardized 100-step probe, evaluated on more than 1,300 fine-tuning runs. | Provides a cheap feature-engineering baseline. Probe cost counts; experiments on additional base models do not automatically prove frozen zero-shot transfer. |

The older foundation remains important: [NCPL](https://arxiv.org/abs/2602.10300) for configuration-to-loss prediction, [Adam-PFN](https://arxiv.org/abs/2508.19733) and [FT-PFN](https://proceedings.mlr.press/v235/rakotoarison24a.html) for partial-curve inference, [LODE](https://arxiv.org/abs/2509.23052) for predictive scheduling, and [MetaPB2](https://github.com/automl/MetaPB2) for reusing historical experiments during control. [Forecasting Model Search](https://arxiv.org/abs/2406.18630) provides an alternative route through checkpoint-weight representations. [RegMix-D](https://arxiv.org/abs/2606.18663) is relevant when the action space expands to data-mixture schedules.

## Define the prediction problem before selecting a backbone

The general interface should describe a conditional distribution:

```text
P(outcome, failure, cost |
  model and task,
  observed training history,
  state summaries,
  proposed action or recipe,
  prediction horizon,
  relevant prior examples)
```

Separate three tasks in the dataset and evaluation:

1. **Before-run prediction:** configuration and budget to expected final metrics.
2. **Continuation prediction:** configuration plus observed prefix to future metrics under the current recipe.
3. **Intervention prediction:** current state plus proposed change to its effect relative to unchanged continuation.

The first two can use passive logs. The third requires evidence about alternative actions. Correlated recipe choices in historical logs do not become controlled interventions merely by feeding them to a larger model.

For the initial intervention task, retain the existing target:

```text
benefit(state, action, horizon)
  = loss(state, unchanged, horizon) - loss(state, action, horizon)
```

Positive benefit means the action helps. Predict failures separately, rather than assigning an arbitrary successful loss to a divergent run. A calibrated failure head requires enough relevant observed failures; if the pilot lacks them, report that prediction as unsupported and use deterministic feasibility checks meanwhile. Externally interrupted runs are censored observations, not evidence of either divergence or successful completion. Later outputs can include several capabilities and forgetting metrics. Runtime should have a separate target that includes hardware, precision, implementation and GPU-count context. Token budgets and wall-clock budgets are not interchangeable.

Specify action semantics precisely. Multiplying the remaining learning-rate schedule differs from replacing its current value; preserving Adam moments differs from resetting them. Optimizer swaps and architecture changes can invalidate state, so they require their own explicit rules and examples.

## Data that is available now

| Source | Verified useful material | Appropriate use |
| --- | --- | --- |
| [NCPL logs](https://huggingface.co/datasets/zhqwqwq/NCPL-Pretraining-Logs) | 5,130 JSON run rows: 2,549 Marin and 2,581 StepLaw; configurations, curves and outcomes. | First configuration and continuation baselines. No controlled branches or full optimizer state. |
| [NCPL implementation](https://github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law) | MIT code, released predictors, a numerical encoding/regression path and scaling-law residual option. | Reproduce a public reference before training a new backbone. |
| [TaskSet](https://raw.githubusercontent.com/google-research/google-research/master/task_set/README.md) | Approximately 29 million curves with hyperparameters from older task families. | Curve priors and historical HPO benchmarks, rather than a modern LLM intervention corpus. |
| [Marin Delphi](https://openathena.ai/blog/delphi/) and [figure data](https://huggingface.co/datasets/marin-community/delphi-blog-data) | Recipe ladders, checkpoints, reproducible configurations and scaling measurements. | Scale-transfer and recipe analyses. Distinguish measured values from fitted or forecast rows. |
| [Pythia](https://github.com/EleutherAI/pythia) | Dense public weight checkpoints and controlled training histories. | State/trajectory studies. Intermediate optimizer states require separate access; a weights-only restart is not original-state continuation. |
| [OLMo checkpoints](https://github.com/allenai/OLMo/blob/main/docs/Checkpoints.md) | Standard training checkpoints include model, optimizer and trainer state. | Candidate source for branching after verifying exact data/RNG restoration and version compatibility. |
| [StepLaw](https://github.com/step-law/steplaw) | Measurements, configurations and fitted laws. | Analytical baselines and configuration effects. |

Preserve metric identity. NCPL's Marin target is C4-en evaluation loss, while its StepLaw target is smoothed training loss. They must not be treated as interchangeable scalar labels. Keep tokenizer, validation set, reduction, sequence policy and source alongside every metric. NCPL excludes unstable/diverged/early-ended runs, making it insufficient for learning failure probability. Its dataset card did not state an explicit dataset license in this inspection; code and model licenses do not automatically settle data reuse rights.

A normalized record should contain source/run/parent-family IDs; model/config/code hashes; model shape; dataset and tokenizer versions; optimizer and schedule; total budget; observed telemetry and missingness; action semantics; horizon; outcome and termination reason; measured accelerator time. Assign source and parent groups before generating prefix windows.

## Proposed model development

**First, establish numerical baselines.** Compare gradient-boosted trees, a small MLP ensemble, nearest-neighbor retrieval and TabPFN where compatible with the data and applicable license. Include configuration-only, curve-only and combined versions. Evaluate released NCPL and ICICLE on the tasks they support. ICICLE requires observed context and is not a zero-observation recipe oracle. Investigate residual prediction over a fitted scaling law, with the law fitted only on training groups.

**Next, test whether richer state actually adds information.** Use loss histories, slope/variance summaries, learning rate, schedule phase, gradient and weight norms, update-to-weight ratios and optimizer-moment summaries. Compare each addition against the cheaper feature set. A small standardized probe is another possible input, but its measured cost must be less than the experiments it avoids.

**Then build a custom encoder if the data justifies it.** A proposed architecture has five input paths:

```text
typed configuration and dataset descriptors ─┐
metric history + token/time coordinates ─────┤
pooled layer/optimizer summaries ────────────┼─ fusion encoder
action or schedule + remaining horizon ─────┤      │
retrieved prior examples / probe results ────┘      ├─ benefit / metric quantiles
                                                  ├─ failure probability
                                                  └─ optional cost prediction
```

A small temporal Transformer or state-space encoder is a candidate for history; a set encoder or depth-binned summaries can handle varying layer counts. Missingness masks distinguish absent measurements from zeros. Normalize using only information available when the query is made. Do not rely exclusively on model names: those names encourage memorization and provide little representation for new families.

Start with direct endpoint or selected-horizon predictions. A step-by-step simulator introduces accumulated error and is unnecessary for answering which candidate is preferable. Only add repeated latent rollouts if experiments show that sequential planning needs them.

Use distributional regression or quantile loss for numerical outcomes, a pairwise ranking objective for sibling actions, and classification for failures. Weighting these objectives is an experiment, not an established recipe. Avoid forcing a preference when action differences are within continuation noise. Calibrate on held-out groups and measure performance as the system abstains more often. Neither ensembles nor conformal methods guarantee calibration under arbitrary distribution shift.

Synthetic curves can teach useful priors. Public real curves can adapt those priors. Controlled branches teach intervention effects. Test each stage against training without that stage: transfer can be negative, and invented synthetic action effects cannot establish real causal behavior. Text or code encoders become relevant only when richer action types have measured labels.

## Collect the missing intervention evidence

Before collecting the full pilot, run a signal check on a few checkpoints. Repeat unchanged continuation and several actions across continuation seeds. If action effects are indistinguishable from noise, revise the horizon/action menu or measurements. Increasing predictor size does not fix a weak or unobserved target.

The existing plan's 32 parents, three checkpoints and nine learning-rate/weight-decay actions are a reasonable engineering pilot. For each checkpoint:

1. Save complete model, optimizer, scheduler, RNG, data cursor/order and scaler state.
2. Verify that unchanged resume reproduces uninterrupted training within a measured numerical tolerance.
3. Restore isolated sibling branches and apply one documented action to each.
4. Continue to the same endpoint with matched randomness where possible.
5. Retain successful, divergent and externally interrupted outcomes with different labels.

These produce 864 outcome records, but only 32 independent parent trajectories. Windows and branches do not increase the independent task count. Scaling up should add diversity of parents and environments, rather than merely denser checkpoints.

At equal per-token cost, reusing verified unchanged parent continuations gives:

```text
32 parent runs + 32 × 8 changed actions × (0.75 + 0.50 + 0.25)
= 416 full-parent-run equivalents
```

Executing all nine continuation branches separately would give 464 equivalents including parents. Actual model sizes and evaluation overhead differ, so these are workload equivalents, not measured GPU-hours. Profile representative runs, then sum GPU count times elapsed hours. Separately record data collection, predictor fitting, evaluation, probes, agent inference and failed jobs.

If offline data and predictor fitting cost C, and each deployment saves S after added online overhead, amortization requires more than C/S deployments when S is positive. This simple calculation should accompany any claimed savings.

## Evaluation that establishes product value

First evaluate configuration prediction, continuation and intervention selection separately. For intervention selection, report action regret against the best executed action, harm relative to unchanged continuation, failure rate, pairwise ranking and uncertainty coverage. The best observed branch is a noisy empirical oracle: repeat leading candidates or report noise-aware differences before claiming precise winners. Forecast MSE is useful diagnostically but cannot substitute for these measures.

Use grouped tests for new configurations/seeds, larger scale, unseen data domains, new action combinations and eventually new architecture families. Keep siblings and closely related experiments together. Freeze final held-out groups before feature and model selection. Report zero-shot and few-example adaptation separately.

Compare against tuned unchanged schedules, nearest-neighbor retrieval, simple controllers, numerical predictors, direct action policies, suitable HPO/control methods and actual short probes. [Centaur](https://arxiv.org/html/2603.24647v3) gives a contemporary reason to include classical HPO, rather than comparing only with an LLM agent.

Then run two agent experiments. In the first, freeze candidate proposals and vary only access to predictions to isolate ranking value. In the second, let the agent adapt its proposals and query the predictor repeatedly. This exposes distribution shift and prediction errors that search can exploit; [Conservative Objective Models](https://proceedings.mlr.press/v139/trabucco21a.html) studies the general surrogate-exploitation problem. Keep exploration and real validation in the loop.

The existing 10% online cost-to-quality improvement is a provisional gate, not a forecast. Prespecify the quality target, failures and statistical comparison. Success requires a material gain against strong baselines without hiding offline cost or worsening required capabilities. If gains disappear against retrieval or short probes, diagnose the representation and economics before increasing capacity.

## API and implementation sequence

The component should accept a batch of actions so many agents can use the same model:

```python
predict(
    task=task_spec,
    state=observed_state,
    candidates=typed_actions,
    horizon=remaining_tokens,
    context=prior_observed_runs,
)
# Per candidate: benefit, metric quantiles, failure probability,
# support assessment, optional cost, and whether a real probe is needed.
```

The support assessment is learned or empirically validated coverage information, not a guarantee. Unsupported requests should be explicit. Predictions and later outcomes need versioned IDs so calibration and reuse can be audited. Agents remain responsible for execution and research strategy.

| Stage | Deliverable | Exit condition |
| --- | --- | --- |
| Public-data baseline | Data schema, ingestion audit, grouped splits, reproducible numerical/curve baselines | Reliable held-out prediction and ranking within declared coverage |
| Branch runner | Deterministic restoration, isolated branches, measured runtime | Resume correctness and observable action signal |
| Intervention predictor | Matched outcome corpus and simple benefit/failure model | Beats retrieval and cheap controls on held-out parents |
| Transfer study | Expanded parents, domain/scale holdouts, optional few-example adaptation | Gain survives meaningful distribution changes |
| Agent integration | Batch API and controlled agent comparisons | Real total-cost or quality improvement |
| Broader model | More actions, richer capabilities and architectures | Each expansion independently earns its added data/compute cost |

This sequence does not require choosing a giant backbone or purchasing a cluster first. Public-data analysis and numerical baselines can start on modest infrastructure. Creating credible intervention labels and validating scale transfer are likely to dominate the research cost; hardware requirements must be profiled for the chosen target jobs.

## Executed inference check

ICICLE's upstream README example ran successfully on CPU in an isolated environment using the bundled ONNX weights. Its output was finite, nonnegative and normalized over 1,000 bins. The input was a toy normalized curve with no ground-truth future, so this establishes installation and inference viability only. [Recorded inputs, versions, commit and model hash](../research/2026-11-19/icicle-smoke.json) make that distinction explicit.

To repeat, check out upstream commit `de92f65990716a826db9ea5637eb219636398326`, use Python 3.12, install the repository with its `serving` extra, and run its documented `OnnxSurrogate` example. The similarly named PyPI package is unrelated. The recorded run used ONNX Runtime 1.32.0 and NumPy 2.3.5. No third-party weights or raw training corpora were added to this repository.

The next concrete work item is the public-data ingestion and baseline comparison, alongside a small checkpoint-restoration runner. The research question remains whether information from prior training can improve the choice of future experiments enough to pay for collecting and using it.
