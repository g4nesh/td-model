# A generalized predictor of future training

Research date: November 22, 2026. This document records the user's clarified goal: forecast future training trajectories and terminal metrics accurately enough to substitute for executing a run for measurement purposes. A controller that chooses interventions at each checkpoint is a possible downstream application, not the primary research objective.

**Assessment:** accurate forecasts are demonstrated within several bounded settings, including some cross-scale and cross-family tests. A broadly reliable substitute for arbitrary unseen training runs is not established by the sources reviewed. The useful next milestone is a reusable, uncertainty-aware forecaster evaluated on long unseen suffixes, with both configuration-only and early-observation modes.

This is a research synthesis and proposed experiment plan. No new predictor was fitted and no GPU job was launched. External measurements are author-reported. The [source register](sources.json) records 27 primary works/resources and inspection depth; it is not a claim to have read every paper in full. Exa requests failed because of exhausted credits; research continued through direct web searches and primary sources.

## Define what the model predicts

The proposed interface is:

```text
forecast(
  architecture, initialization/pretrained checkpoint, data recipe,
  optimizer, complete planned schedule, total training budget,
  evaluation definition, optional observed prefix, future query budgets
) -> future metric trajectory, terminal metric, predictive uncertainty
```

A forecast can be issued once before training or after a small pilot. Producing predictions for future steps does not require making decisions or querying the forecaster at every update. An optional later refresh should be evaluated separately from the original frozen forecast.

There are three separate claims to evaluate:

| Mode | Information available | Question |
| --- | --- | --- |
| Before training | Recipe and relevant historical runs; no observations from this target run | Can we forecast a new run before launching it? |
| Early forecast | Same information plus, for example, the first 5% of this run | Can a small observed prefix substitute for the remaining measurements? |
| New regime | A held-out size, horizon, architecture, data recipe, or optimizer | Which changes does the predictor generalize across without retraining? |

The future schedule is an input, not a choice the predictor must make. If the schedule responds to future validation loss, that policy and its hidden future observations introduce another modeling problem. Start with fully specified schedules, then test known adaptive policies separately.

Forecasting final metrics does not produce usable trained weights. It can replace selected exploratory measurements, while a model intended for deployment still has to be trained. Predicting weights is a distinct objective; [NiNo](https://arxiv.org/abs/2409.04434v3) periodically predicts near-future parameters during optimization, rather than replacing an entire run with a terminal-metric forecast.

## What prior work has established

### Configuration and scaling forecasts

| Work | Evidence relevant to this goal | Important boundary |
| --- | --- | --- |
| [Kaplan scaling laws](https://arxiv.org/abs/2001.08361), 2020; [Chinchilla](https://arxiv.org/abs/2203.15556), 2022 | Loss can be modeled from model size, data and compute; fitted laws guide scaling choices. | Recipe-dependent empirical relationships, not a general mapping from arbitrary training programs. |
| [GPT-4 technical report, section 3.1](https://cdn.openai.com/papers/gpt-4.pdf), 2023 | Reports predicting held-out code loss using smaller models with at most 1/10,000 of the compute, without using partial GPT-4 results. | Same training methodology and a deliberately predictable stack. A strong feasibility example, not a universal off-the-shelf predictor. |
| [NCPL](https://arxiv.org/html/2602.10300v1), 2026 | Fine-tunes Qwen3-1.7B on configuration-to-loss data, including full curves. Reports 20–40% lower prediction error than Chinchilla and tests up to 10× training-set compute. | More than 3,000 training logs from Marin/StepLaw; larger-size tests are not arbitrary new-architecture/data tests. Unstable and unfinished runs were filtered. |
| [Meta Models](https://arxiv.org/html/2610.37001v1), 2026 | Uses frozen TabPFN with numeric context and scaling-law residuals across several prediction tasks. Competitive with NCPL, with mixed larger-scale results. | Reuses a backbone with task-specific labeled context and processing; this is not prediction without relevant historical examples. |

An especially instructive Meta Models case froze a forecast after 3.84% of a large run. Its reported MAE was 0.0216 on 14 later checkpoints, versus 0.0576 for an official scaling-law comparator that lacked the target prefix. **Scoring ended at 14.61%, and the completion forecast remains untested in the inspected manuscript.** The predictions were frozen before outcomes, but scoring rules were finalized after two outcomes arrived. This supports useful forecasting while leaving the full-horizon claim open. [Prospective appendix D.1](https://arxiv.org/html/2610.37001v1).

### Learned extrapolation from early observations

| Work | Relevant method | Implication |
| --- | --- | --- |
| [Freeze-Thaw](https://arxiv.org/abs/1406.3896), 2014; [LCNet](https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/17-ICLR-LCNet.pdf), 2017 | Gaussian-process or Bayesian-neural models of partial curves and configurations. | Early-curve forecasting has a substantial history. |
| [LC-PFN](https://arxiv.org/abs/2310.20447), 2023 | A synthetic-prior-trained Transformer predicts future curve distributions; evaluated on 20,000 real curves across 53 datasets. | A single curve prior can transfer across tasks, subject to its prior and observed inputs. |
| [FT-PFN / ifBO](https://proceedings.mlr.press/v235/rakotoarison24a.html), 2024 | Configuration-aware in-context curve extrapolation in a single forward pass. | Strong baseline for conditioning on several related partial runs. |
| [Adam-PFN](https://arxiv.org/html/2508.19733v2), 2025 | Trains on real TaskSet curves with augmentation, specializing to Adam hyperparameters. | Real-run pretraining helps in tested settings; fixed search-space assumptions and budget-dependent OOD results limit universality. |
| [NSL-PFN](https://proceedings.mlr.press/v267/lee25q.html), ICML 2025 | Synthetic scaling-curve pretraining for Bayesian extrapolation. | Include uncertainty-aware scaling baselines, not just a fitted power law. |
| [ICICLE](https://arxiv.org/html/2611.24469v1), November 2026 | 1.28M-parameter predictor with a variable-hyperparameter set encoder and synthetic priors including divergence/noise. | Immediately practical baseline; benchmark-table HPO regret does not establish a target terminal-loss tolerance. [Code and ONNX weights](https://github.com/lauritsf/icicle). |

These predictors are often evaluated through hyperparameter optimization. For this project, use their forecasting outputs and measure forecast accuracy directly; a method's success at selecting promising runs does not prove that its predicted losses match executed runs closely.

### Predicting complete trajectories and richer outcomes

| Work | Relevant contribution | Boundary |
| --- | --- | --- |
| [LR-annealing law](https://arxiv.org/abs/2408.11029), 2024; [Multi-Power Law](https://arxiv.org/html/2503.12811v1), 2025 | Predict whole loss curves using schedule-dependent quantities; the latter tests unseen schedule shapes and horizons. | Strong structured baselines. Their fitted relationships are not guaranteed across arbitrary recipes. |
| [Functional Scaling Laws](https://arxiv.org/abs/2509.19189v4), NeurIPS 2025 | Derives full loss dynamics in kernel regression using intrinsic time; tests empirical surrogates on 0.1B–1B LMs. | The theorem is for its controlled model, not all neural training. |
| [Effective Learning Rate](https://arxiv.org/abs/2608.24814), 2026 | LR and parameter-norm coordinates improve tested trajectory alignment and transfer. | Normalization and timescale matter; derived features deserve testing, not universal assumptions. |
| [2019 training forecaster](https://openreview.net/attachment?id=ByxHJeBYDB&name=original_pdf); [LODE](https://arxiv.org/html/2509.23052v1), 2025 | Learned models generate future training trajectories conditioned on history/schedules. | Direct conceptual predecessors; scheduler results do not establish a general high-precision emulator. |
| [Forecasting Model Search](https://arxiv.org/html/2406.18630v1), 2024; [Nowcasting Future Performance](https://arxiv.org/html/2611.06512v1), November 2026 | Checkpoint representations provide prediction features beyond scalar curves. | A rationale for state ablations, not proof that expensive weight encoders are necessary. |
| [Early-training telemetry](https://arxiv.org/html/2608.03709v1), August 2026 | Trees predict outcomes from early measurements, with reported benefit from gradient/weight features. | Short vision schedules; high within-domain accuracy does not establish long-horizon LM forecasting. |
| [NeuNeu](https://arxiv.org/html/2601.19831v3), October 2026 revision | Uses token-level validation information and observed accuracy histories to forecast downstream accuracy. Reports 1.99 percentage-point MAE across 66 tasks versus 3.56 for logistic laws; tests unseen families/tasks. | Forecasts accuracy with early observations, not arbitrary terminal loss from configuration alone. A useful direction for richer metric heads. |

## How close can prediction get to actually running training?

**The evidence supports a bounded version of the ambition.** Predicting aggregate held-out loss under known training conditions is plausible and sometimes very accurate. Generalization across recipes and distribution shifts remains the harder challenge. No reviewed result establishes uniformly near-exact forecasts across arbitrary datasets, architectures, optimizers, evaluation metrics and long horizons.

The following is statistical reasoning, not a claimed theorem about neural-training impossibility. Let X contain everything the forecaster observes and Y the eventual metric. Even an ideal conditional-mean predictor has expected squared error E[Var(Y | X)]. If unobserved initialization, minibatch order, stochastic operations or data properties materially change Y, a point estimate cannot recover all of that variation. Providing additional state can reduce this conditional uncertainty. A deterministic full-state replay is a different information setting; there is no claim here that predicting it is impossible, or that its computation can always be shortcut.

Two nearly identical early loss curves can conceal different internal progress. [Grokking](https://arxiv.org/abs/2201.02177) demonstrates delayed generalization in small algorithmic tasks, motivating stress tests rather than a universal smooth-curve assumption. Related evidence on [ill-behaved learning curves](https://bnaic2025.unamur.be/accepted-submissions/accepted_oral/067%20-%20Transformers%20Also%20Struggle%20with%20Extrapolating%20Ill-Behaved%20Learning%20Curves.pdf) concerns **sample-size** curves; it is a caution about extrapolation, not a direct long-training benchmark.

For a precise scientific target, replace “very accurate” with a metric tolerance, horizon, coverage and population:

- For mean negative log likelihood L in natural-log units, perplexity is exp(L). A per-run absolute error at most 0.01 nats implies a perplexity ratio within exp(±0.01), about ±1%. An average MAE of 0.01 does not guarantee that bound for each run.
- Log loss and perplexity are therefore one underlying target when evaluation and tokenization match. They are not two independent validations. Cross-tokenizer loss comparisons require explicit common measurement semantics.
- KL divergence needs a fixed reference distribution, direction, evaluation inputs and aggregation. Teacher-to-student and student-to-teacher KL are different targets; ordinary cross-entropy logs do not supply arbitrary KL labels. For a fixed reference P, KL(P || Q) = H(P,Q) - H(P), but H(P) must be known/estimated to recover the level.
- Forecast uncertainty about the underlying mean separately from the variability of an individual realized run. Evaluate both against repeated-seed data. Report uncertainty bands with their widths, not coverage alone.

## What our existing results mean under the clarified objective

The [saved analysis](../analysis-2026-11-22/README.md) found that configuration plus an observed prefix reduced endpoint MAE relative to configuration alone on two NCPL tasks. Those results directly motivate this forecasting project. They are per-task predictors on exposed retrospective data, not a shared forecasting model or an exact published-baseline reproduction.

The GPU action tie neither validates nor refutes the generalized forecaster. That study trained small intervention-benefit models and measured action selection. Requiring varying action winners, as proposed in the earlier review, is unnecessary for the primary forecasting objective. Preserve the old study and its conclusions as historical evidence; prioritize suffix accuracy and generalization now.

The current [corpus manifest](../../catalog/collected_snapshot.json) contains 247,153 metric records, but 238,180 are supervised-benchmark records. It is not 247,153 independent LM experiments. NCPL contributes 5,088 deduplicated records; collected Delphi records are endpoint summaries, so cannot currently support prefix/suffix tests. Dataset identity, missing metadata, source filtering, PD1 numerical tails and sibling records require explicit handling.

## A staged experiment program

### 1. Establish the forecasting benchmark with saved data

Create a retrospective development benchmark first, preserving all original artifacts. For each eligible complete trajectory, expose prefixes of **0%, 1%, 5%, 10%, 25% and 50%**, and forecast the endpoint plus a fixed grid across the unseen suffix. Zero-prefix prediction is a separate configuration-conditioned task; some curve-only models cannot perform it without related context.

Define temporal extrapolation ratio as queried budget / last observed budget (undefined at zero). Report performance at 2×, 5×, 10× and 20× where recorded trajectories support those queries. A 5%-to-100% forecast is 20× on this definition. Report query budgets in tokens/updates as well as fractions: a fractional curve split alone does not test longer absolute horizons than the predictor saw during training.

Use separate evaluations for: new runs of familiar recipes; held-out configuration combinations; larger models; longer absolute horizons; unseen schedule families; unseen data recipes; unseen architectures/optimizers; and compound shifts. Treat random-seed holdouts as repeatability evidence, not novel-recipe generalization.

Keep entire parent/configuration groups and all their metrics, prefixes and branches in one split. All meta-model fitting, tuning, calibration and residual-law fitting must obey that split. A test run's permitted prefix can condition its forecast at inference; its later observations cannot enter context. Do not normalize using the target run's final loss, future extrema or full-curve statistics. Smoothing prefix features must be causal. Pin pretraining provenance for published predictors so an apparent holdout is not already in their training data.

Compare last-value persistence, prefix power-law/GP fits, nearest-run retrieval, trees, MLP ensembles, law-plus-residual regression, TabPFN, and applicable LC-PFN/FT-PFN/NSL-PFN/ICICLE/NCPL interfaces. Separate configuration-only from prefix-conditioned information budgets. Test published splits where recoverable, but label comparisons on previously seen public data as retrospective.

**Decision:** identify which sources, horizons and shifts remain inaccurate after strong baselines. Do this before spending on a new large backbone.

### 2. Fit one shared forecaster and test its representations

Start with a numeric configuration encoder plus an optional prefix encoder and a query head for future budgets. Condition on the planned future schedule, metric identity and source semantics. Compare against a hybrid that predicts residuals around a law fitted only to training groups. Reuse the same trained parameters across eligible tasks; compare with separate task-specific models under recorded budgets.

Ablate: configuration alone; configuration plus scalar curves; richer per-example/token-loss summaries; inexpensive layer/update/optimizer summaries; and, only if justified, checkpoint embeddings. Use matched examples and count feature-extraction cost. Compare direct multi-horizon prediction with autoregressive rollout to measure accumulation of forecast error. If coherent curve samples matter, test joint trajectory sampling; calibrated marginal intervals alone do not guarantee coherent paths.

Train on partial trajectories with varying observed lengths. Prevent long or densely logged runs from dominating through run/family-balanced sampling. Evaluate whether adding diverse real trajectories, synthetic-prior pretraining, or increasing model size improves **held-out-family** error. Model scaling is an experiment, not an assumption.

### 3. Quantify the remaining uncertainty with new controlled runs

After the retrospective benchmark identifies a tractable family, propose a bounded prospective pilot. An illustrative design is **3 model sizes × 2 planned schedules × 4 development-specified recipe variants × 3 independent seeds = 72 complete runs**. These are 24 configuration cells, not 72 independent families. Actual sizes, budgets and GPU cost remain unresolved until profiling; this is not a launch request or a statistically powered confirmation design.

Freeze predictions at 0%, 5% and 10%, then execute to completion for ground truth. Include a predesignated longer-horizon subset only after profiling. Repeated seeds estimate between-run variability. A smaller matched-prefix continuation subset can isolate future sampling variability conditional on a checkpoint; it does not require selecting interventions. Record failures and infrastructure censoring separately.

### 4. Test genuine transfer using new sources

Add [DataDecide](https://github.com/allenai/DataDecide) for controlled data/scale variation and [Pythia](https://github.com/EleutherAI/pythia) for checkpoint-rich trajectories. Neither is in the current collected corpus. DataDecide offers 25 corpora across 14 sizes; Pythia releases 154 checkpoints per model. Checkpoints are correlated observations. Use released evaluation logs first and extract expensive checkpoint features only for a budgeted subset.

Use a frozen new-family test and a distinct few-shot adaptation test with fixed labeled-context budgets. Record whether a new family means architecture, data, optimizer, or a combination. Success across sizes of the same recipe is valuable, but supports a narrower claim than arbitrary new recipes.

### 5. Test whether forecasts can replace measurements

The first primary metric should be family/run-balanced **terminal-loss error at a fixed early observation budget**, reported per compatible metric cohort. Add suffix error, median and 90th/95th-percentile errors, fraction within a prespecified tolerance, probabilistic scores, interval coverage/width and separate divergence/censoring outcomes. Avoid hiding difficult families inside one pooled average.

For example, a proposed milestone could be terminal validation loss within 0.01 nats on at least 90% of a declared held-out population after 5% observed training, with honest 90% predictive intervals and demonstrable improvement over the strongest matched-information baseline. This is an illustrative target to choose based on practical needs and pilot noise, not a result or a frozen requirement. Quantify sampling uncertainty in the fraction meeting tolerance using independent groups.

Measure forecast error versus observation cost. “5% observed” is not automatically “95% saved”: account for evaluation, logging, pilot runs, inference and amortized forecaster training. Confirmation runs must finish for scoring, so skipped compute is initially a counterfactual cost estimate. Later deployment studies can measure realized savings when a forecast actually replaces a planned exploratory measurement.

## Where a contribution could remain

The broad idea of a model predicting other models' training is established. Promising research questions are whether we can achieve a substantially longer reliable forecasting horizon, transfer across previously unseen recipe families, infer useful latent state from cheap measurements, adapt using few new examples, and recognize when extrapolation is unreliable. A strong dataset and prospective evaluation of these properties can itself be useful.

My recommended first study is **a shared configuration-plus-prefix predictor, tested on frozen long suffixes and held-out families, against strong numeric and structured-law baselines**. Keep configuration-only prediction as a first-class track. Begin with a single well-defined validation-loss target, then add downstream accuracy and explicitly defined KL measurements once the loss forecasting claim is supported.

This research direction supersedes intervention selection as the main project objective. Existing branch protocols and their unfinished confirmation bindings remain unchanged; they are not automatically a forecasting protocol. No new resource cap, scientific threshold or GPU allocation has been silently frozen.
