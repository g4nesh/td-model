# TD Model research assessment and benchmark plan

Research cutoff: November 9, 2026. Assessment of the repository at commit `90777bf`. This is a research recommendation; no experiments or published results were reproduced.

**The broad idea already exists.** Models have been trained on historical training runs to forecast learning curves, predict interactions between hyperparameters, guide online changes, and transfer information between tasks. A custom architecture, a larger corpus, or calling the predictor a training world model would not establish novelty. The strongest direction for TD Model is to test whether a compact numerical model can predict the eventual benefit of combined interventions from the current training state, transfer to unfamiliar workloads, and improve decisions after all measurement and training costs are counted.

“Better than Qwen” should mean better on a defined prediction or decision task, with matched information and training data. It does not mean better general language understanding or guaranteed superiority to every possible fine-tuned language model. A search can identify close predecessors and plausible gaps; it cannot certify that an idea has never been investigated.

The most relevant verified predecessors are:

| Work | What has already been done | Boundary that matters here |
| --- | --- | --- |
| [Forecasting Deep Learning Dynamics, 2019](https://openreview.net/pdf?id=ByxHJeBYDB) | A Transformer models training observations and changing hyperparameter schedules; policies learn inside its simulator. Controls include learning rate, weight decay, momentum, and dropout. | Task/architecture-specific collection, including 10,240 initial curves per setting. Cross-task corpus pretraining is future work. Its simulator speed is not an end-to-end saving after collecting those runs. [Readable manuscript](https://scispace.com/pdf/forecasting-deep-learning-dynamics-with-applications-to-1xt19pennx.pdf). |
| [LODE](https://arxiv.org/html/2509.23052v1) | Learns loss, validation, and learning-rate dynamics from sweeps and generates adaptive schedules using the current run's history. | Five separate dataset/model-specific predictors, 100 trajectories each. No general transfer result or optimizer-state representation. [Code](https://github.com/SampsonML/DynamicLearningRateLODE) is available. |
| [MetaPB2](https://agl-kit.de/assets/pdf/paper/TMLR-MetaPB2-2025.pdf) | Transfers historical runs into population-based online hyperparameter adaptation using a multitask Gaussian process. | Evaluated in reinforcement learning with aligned continuous search spaces and concurrent populations. Population and adaptation costs matter. [Code](https://github.com/automl/MetaPB2). |
| [Adam-PFN](https://arxiv.org/html/2508.19733) | A purpose-trained numerical Transformer learns probabilistic learning curves from 878 TaskSet tasks and controls freeze/thaw allocation. Training augments sampled data into two million curves. | A fixed hyperparameter space and allocation among configured runs. Its advantage on new real-world tasks is budget-dependent; FT-PFN overtakes it at larger budgets. A public Adam-PFN checkpoint was not established in this review. |
| [NCPL](https://arxiv.org/html/2602.10300) | A modified Qwen3-1.7B predicts loss from full configurations and explicitly learns optimizer/weight-decay interactions, including on larger models. | Configuration-to-outcome prediction, without a live observed prefix or a matched change-versus-continue target. Failures are filtered. Public [code](https://github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law), [data](https://huggingface.co/datasets/zhqwqwq/NCPL-Pretraining-Logs), and [weights](https://huggingface.co/OptimizerStudy/NCPL-final). |
| [NNGPT](https://openaccess.thecvf.com/content/CVPR2026W/CVPR-NAS26/papers/Kochnev_NNGPT_Rethinking_AutoML_with_Large_Language_Models_CVPRW_2026_paper.pdf) | Integrates a code-aware trained predictor with an LLM code-generation/execution loop. It uses code, metadata, and early metrics to forecast final accuracy and stopping epoch. | Continuation forecasting and component-level evidence, primarily vision; not paired alternative intervention prediction. [Code](https://github.com/ABrain-One/NN-GPT). |
| [L-State micro-interventions](https://arxiv.org/html/2609.08618) | Measures checkpoint responses to four probes, predicts training-action responses across held-out model families, and evaluates action regret. | Rank-4 LoRA, eight AdamW steps/32 examples per action, with optimizer moments reset. This is short adaptation, not complete-state continuation to a distant endpoint. |
| [TuneAhead](https://arxiv.org/html/2606.17660) | LightGBM predicts fine-tuning outcomes from dataset descriptors and a 100-step probe, using over 1,300 Qwen2.5-7B-Instruct runs. | Restricted LoRA/hyperparameter setting. Reported 370-run test RMSE is 1.47 percentage points; cross-family universality is not demonstrated. |
| [Gradient Flow Matching](https://arxiv.org/html/2505.20221v1) | Learns optimizer-aware weight evolution and forecasts future weights, including architecture-transfer experiments. | Weight prediction on small/synthetic and CIFAR-10 workloads; not long-horizon intervention ranking. Its results also show that better weight MSE need not mean better task loss. |
| [Receiving-state and update dynamics](https://arxiv.org/html/2611.01345) | Studies optimizer memory, receiving-state dependence, and predicting an update's effect before applying it. | A directional expansion using the already formed update, rather than a corpus-trained long-horizon predictor. State-aware prediction itself is therefore not a new claim. |

The repo's research map is broadly sound, but should give L-State more weight and add TuneAhead, Gradient Flow Matching, receiving-state/update prediction, and DABO. [Predict Before You Modify](https://arxiv.org/html/2610.13991v2) is adjacent: its forecaster is an editable program invoking a frozen LLM to assess agent-code modifications. It does not establish a weight-trained numerical simulator for neural training.

**A purpose-built model can compete with Qwen, but being purpose-built is not the reason to expect a win.** NCPL already includes numerical MLP embeddings, a regression head, and a residual target relative to a scaling law. It is more specialized than an LLM prompted to guess a number. Its Table 1 supplies a particularly useful comparison:

| Predictor | Marin OOD final-loss MAE | StepLaw OOD final-loss MAE |
| --- | ---: | ---: |
| Fine-tuned Qwen3-1.7B | **0.0168** | 0.0223 |
| Transformer trained from scratch, 1.7B | 0.0207 | 0.0225 |
| Transformer trained from scratch, 135M | 0.0266 | **0.0199** |
| XGBoost | 0.0325 | 0.0246 |

These are author-reported results from [NCPL Table 1](https://arxiv.org/html/2602.10300), using its source-specific targets and splits. The smaller scratch model already wins on the narrower StepLaw setting; pretrained Qwen wins on more heterogeneous Marin configurations. Beating the Qwen row alone on StepLaw would not beat the strongest reported baseline. Switching to an intervention task also requires retraining appropriate comparators on the same state/action inputs; comparing a state-rich custom model only against a configuration-only NCPL model would confound architecture with access to information.

**The data problem is more important than the phrase “millions of patterns.”** Millions of telemetry windows from a few runs are correlated observations, not millions of independent experiments. Passive runs show what happened under their chosen recipes. They do not directly reveal what would have happened after an alternative mid-run intervention from the same checkpoint. Broader passive data can help pretraining, but controlled branch labels are needed for the proposed action-effect claim.

| Available resource | Useful content | What it cannot establish by itself |
| --- | --- | --- |
| [TaskSet](https://github.com/google-research/google-research/blob/master/task_set/README.md) | Approximately 29 million learning curves with hyperparameters; substantial historical data for forecasting and allocation. | Mostly small/older workloads, TF1-era implementation, fixed recipes. No complete-state intervention corpus established. Verify data-specific license before redistribution. |
| [Full LCBench](https://github.com/automl/LCBench) | 2,000 configurations across 35 datasets, 50 training epochs; full logs include global/layerwise gradient statistics, metrics, and runtime. | Static MLP recipes. Lightweight versions may omit rich telemetry. [YAHPO's FAQ](https://slds-lmu.github.io/yahpo_gym/frequently_asked.html) warns about initial and duplicate-final logged epochs. |
| [PD1 / HyperBO](https://github.com/google-research/hyperbo/) | Public deep-learning hyperparameter evaluations and per-step metrics; CC-BY-4.0 data. | Primarily configuration/curve data. Use measured traces rather than silently substituting a fitted surrogate. |
| [NCPL logs](https://huggingface.co/datasets/zhqwqwq/NCPL-Pretraining-Logs) | 5,130 retained LM runs: 3,225 train, 796 ID, 1,109 OOD in the paper. | Unstable, diverged, and terminated runs filtered. Marin uses C4-en evaluation loss; StepLaw uses smoothed training loss. These targets are not interchangeable. Original-run optimizer checkpoints are not implied by released predictor weights. |
| [YAHPO Gym](https://github.com/slds-lmu/yahpo_gym) and [HPOBench](https://github.com/automl/HPOBench/) | Fast surrogate/tabular/real HPO interfaces for debugging and comparisons. | A surrogate's answers are not real intervention outcomes. Pin software/data versions and audit overlap of underlying datasets. |
| [Pythia](https://github.com/EleutherAI/pythia) | 154 public weight checkpoints per model and documented training/data order. | Intermediate optimizer states are not generally served; final-step states and author contact are described. Weight-only snapshots cannot guarantee exact optimizer-preserving forks. |

None of the inspected releases provides the full combination of matched interventions, preserved optimizer history, long-horizon outcomes, failures, and transfer splits required here. A carefully released benchmark for that combination could itself be a useful contribution.

**My preferred research hypothesis is narrow enough to falsify:** a numerical predictor trained on matched interventions can rank previously unobserved combinations of learning-rate and weight-decay changes on new parent trajectories, with lower final-horizon regret and lower decision cost than strong state-matched baselines.

For state `s`, define:

```text
advantage(s, action) = final_loss(s, unchanged) - final_loss(s, action)
interaction(s, A, B) = advantage(s, A+B)
                       - advantage(s, A) - advantage(s, B)
```

Positive advantage means helpful; positive interaction means the joint intervention helps more than adding the two individual advantages. All outcomes must use the same terminal horizon and defined continuation policy.

A reasonable candidate model would combine numerical configuration features, a short telemetry history, per-layer optimizer/gradient summaries, and a typed action encoding. A small temporal encoder plus a permutation-invariant layer encoder could feed an ensemble that predicts advantage and failure probability. Interaction terms and optimizer-informed normalization are hypotheses to test, not established novel mechanisms. Start with trees and an MLP; scale the architecture only if data-size curves and held-out performance justify it.

Three experiments would make that hypothesis informative:

1. **Interaction generalization.** Hold out selected joint actions while exposing their component settings and other combinations on source tasks. Compare against additive-action prediction, trees with explicit `learning_rate × weight_decay` features, retrieval, MLPs, scratch Transformers, and Qwen-style regressors with the same inputs. The AdamW update already couples LR and weight decay, so rediscovering that product is not a new phenomenon. Individual-action data alone do not identify arbitrary unseen interactions without further assumptions or shared structure.
2. **Cheap state versus probes.** Test whether optimizer summaries predict useful responses without paying for fixed diagnostic training. L-State Appendix J reports that its four probes cost 32 optimizer steps/128 examples, equal to executing four target actions in training work. A predictor needs to save more than it spends. Compare no probes, fixed probes, uncertainty-triggered probes, and direct evaluation, including evaluation overhead and reuse.
3. **Long-horizon and closed-loop transfer.** First test one intervention per checkpoint. Then separately test repeated decisions on states produced by the controller itself. Hold out parent families, domains, and scales; reserve a genuinely different architecture family for confirmation. A model trained on single interventions can be exploited by its own controller and fail on sequences it never saw.

These are plausible research gaps, not verified claims of first invention. The 2019 forecaster, MetaPB2, L-State, active experimental design, and structured optimization already threaten broad versions of all three. The contribution must be a measurable new capability or efficiency improvement under a clear protocol.

**The existing experiment plan has strong controls but is not yet a foundation-model training plan.** Preserve its complete checkpoint restoration, no-change controls, parent-group splits, failure retention, and separation of validation from final testing. Its 864 outcomes come from only 32 parents. That supports a feasibility study and simple predictors, not a claim of universal training knowledge.

The pilot is also more expensive than the parent count suggests. Under constant per-token training cost for each parent, and reusing the verified unchanged continuation:

```text
work per parent = 1 + 8 × (0.75 + 0.50 + 0.25) = 13 full-parent equivalents
32 parents: 416 normalized full-parent token-work equivalents
```

Executing all nine actions separately gives 14.5 per parent, or 464 normalized equivalents. These are derived token-work estimates, not GPU-hour estimates; different model sizes, evaluation, I/O, and throughput still require profiling. Verify restoration on a tiny workload first, then decide whether dense branching or additional independent parent diversity is the better use of compute.

**There are concrete benchmarks to target, but they test different claims.**

| Stage | Evaluation and baseline targets | What a win would mean |
| --- | --- | --- |
| 1. Public LM outcome prediction | Reproduce NCPL's grouped ID/OOD split and the table above. Preserve target semantics and compare Qwen, scratch 135M/1.7B, XGBoost, and scaling fits. | Better configuration-to-loss prediction on an existing protocol. It does not establish mid-run intervention control. |
| 2. Curve forecasting and allocation | TaskSet, full LCBench, and raw PD1; ifBO/FT-PFN, Adam-PFN, DyHPO/DPL, Hyperband/ASHA, and DABO when reproducible. Measure ranking and budgeted HPO regret, not only curve error. | Better use of limited training budget among candidate recipes. |
| 3. Controlled intervention benchmark | The repo's forked small-LM pilot; compare unchanged/tuned schedules, plateau/random control, retrieval, direct policy, alternative predictors, real short probes, and executed-branch oracle. | Better selection of a change from the current checkpoint. This is the decisive test of the proposed model. |
| 4. Real closed-loop training | [EPFL's LLM optimizer benchmark](https://github.com/epfml/llm-optimizer-benchmark), then a pinned [AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency/blob/main/docs/DOCUMENTATION.md) release. | Lower time/compute to a fixed quality target, with all controller overhead counted. |
| 5. Agent usefulness | Same agent with and without the predictor, same candidates/tools/budget. [PostTrainBench](https://arxiv.org/html/2603.08640v1) or [FT-Dojo](https://arxiv.org/html/2603.01712) are later broader tests. | An improvement caused by the critic in a complete training system, beyond offline forecast quality. |

[DABO's CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_DABO_Difficulty-Aware_Bayesian_Optimization_with_Diffusion-Learned_Priors_CVPR_2026_paper.pdf) is an additional competitor missing from the repo. It reports a prior trained on 120,000 real curves and final normalized regret of 0.014, 0.028, and 0.039 on LCBench, PD1, and TaskSet, versus ifBO's 0.016, 0.034, and 0.044, under its own 1,000-step/ten-seed protocol. It does not compare against Adam-PFN, and a code release was not established here. Reproduce its preprocessing and source/task separation before treating those numbers as comparable targets.

[EPFL's study](https://arxiv.org/html/2509.01440) shows that optimizer rankings vary with model size, batch size, and horizon. Strong comparisons therefore need more than default AdamW: include tuned AdamW and relevant competitors such as AdEMAMix, D-Muon, or MARS in the appropriate regime. The released training code is a useful starting point, but exact full-state restoration still needs verification.

AlgoPerf's inspected current documentation describes nine workloads and 4×A100, with time to specified validation quality and adaptation on the clock. Its [release notes](https://github.com/mlcommons/algorithmic-efficiency/releases) differ from the original paper's protocol, including removal of held-out workloads. Pin the harness/release; do not mix historical and current benchmark rules.

Before final evaluation, freeze success thresholds and failure handling. Report parent-group uncertainty, action regret, harmful-action frequency, failure calibration, and the regret/coverage tradeoff when the model abstains. For compute, report both deployment cost and total development cost. A useful amortization calculation is `offline corpus and predictor cost / measured saving per deployment`, only when the denominator is positive. [Independent evaluation of VeLO](https://proceedings.mlr.press/v239/rezk23a/rezk23a.pdf) illustrates why enormous meta-training cost and attractive loss curves do not establish practical superiority.

The first decision gate should be whether a simple predictor beats unchanged training and cheap controls on held-out final-horizon regret. The second is whether state and interaction modeling add value over state-matched baselines. The third is prospective compute savings in real closed-loop runs. If the first fails, investigate state sufficiency, noisy labels, action coverage, and distribution shift before increasing model size.

An emerging [CA-HPO conference abstract](https://neurips.cc/virtual/2026/poster/155538) also claims intervention-invariant training representations. No dated full manuscript, code, or verified availability before the cutoff was established; its December poster date is later than the cutoff. Treat it as a watch item, not evidence for its advertised speedup.

This review used Exa across four workstreams: 27 searches requesting 186 result slots, including duplicate and irrelevant results. Search slots are not unique papers or full-text readings. Selected primary papers, official code documentation, and dataset descriptions were inspected; release documentation is not proof that an artifact runs correctly. The accompanying `sources.json` records evidence, numerical targets, and search-accounting limitations. The existing literature map and experiment plan were preserved.
