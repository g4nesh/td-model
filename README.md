# TD Model

Research toward a reusable model that predicts how a training intervention will change a running model's eventual performance. The proposed model acts as a numerical critic for a coding agent or training controller: it scores candidate changes before spending compute on them.

**Status:** research and experiment design, with a standard-library protocol validator. No training pipeline, trained predictor, or experimental results have been implemented yet.

## Research question

Can a model trained on previous training interventions rank proposed changes on unseen training conditions, allowing a controller to reach target quality with fewer real experiments than strong tuning and agent baselines?

The prediction target is improvement relative to continuing the existing recipe:

```text
benefit(state, action) = final_loss(state, continue) - final_loss(state, action)
```

Positive values mean the intervention helps. Inputs would include configuration, recent training history, optimizer-state summaries, remaining budget, and a proposed action. Outputs would include predicted benefit, uncertainty, and failure risk.

## Start here

- [Experiment sequence and decision gates](docs/experiment-plan.md)
- [Checkpoint branching and data contract](docs/branching-protocol.md)
- [Statistical analysis and confirmatory claims](docs/statistical-analysis.md)
- [Baselines, ablations, and benchmark protocols](docs/baselines-and-ablations.md)
- [Machine-readable study template](protocols/study-template.json)
- [Research assessment and benchmark opportunities](exa-results/novelty-assessment-2026-11-09/assessment.md)
- [Annotated research map — 41 works and datasets](docs/literature.md)
- [Original research map as JSON](exa-results/training-dynamics-2026-11-09/source-map.json)
- [Original research map as HTML](exa-results/training-dynamics-2026-11-09/source-map.html)

The literature search cutoff is November 9, 2026. The source map records 303 search-result slots, including duplicates; this is not a count of unique papers read in full. Reported paper results have not been independently reproduced.

## First milestone

Build a checkpoint-forking evaluator. Save complete training state, fork controlled learning-rate and weight-decay interventions, continue to a common endpoint, and measure failure-aware selection quality and action regret on held-out training conditions. Start with inexpensive predictive baselines before a larger sequence model.

The affordable engineering pilot has **8 parent trajectories, one midpoint checkpoint, and nine actions: 72 planned outcome slots**. These correlated observations are for development, not a confirmatory transfer claim. With verified reuse of unchanged controls, the nominal training work is 40 full-parent token-work equivalents, before evaluation, profiling, repeats, and overhead. This supersedes the initial 32-parent, three-checkpoint collection proposal as the first pilot.

The later confirmatory study uses fresh independent recipe families, a frozen predictor and comparator, failure-aware paired comparisons, and a separate failure-risk guardrail. Sample size comes from power and cost analysis after the pilot; neither a statistical result nor a GPU allocation is implied. Dataset/model revisions, numerical tolerances, hardware, measured costs, and spending caps remain explicit unresolved fields in the study template.

## Prior art and claim boundaries

The broad idea is established. The [2019 training forecaster](https://openreview.net/pdf?id=ByxHJeBYDB) and [LODE](https://arxiv.org/html/2509.23052v1) model training dynamics for control; [MetaPB2](https://openreview.net/forum?id=d9htascfP8) transfers historical experiments into online adaptation; [NCPL](https://arxiv.org/html/2602.10300) predicts loss from training configurations; and [OPAL](https://arxiv.org/abs/2610.33826) modifies optimizer code during training.

A contribution here would require demonstrated transfer, better intervention decisions, or lower total cost against relevant reproduced baselines. Combining these components is not itself evidence of novelty or superiority.

## Development environment

The repository contains protocols, research data, and a small design validator with no third-party dependencies. Run the current checks with Python 3:

```sh
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
python3 -m json.tool exa-results/novelty-assessment-2026-11-09/sources.json > /dev/null
python3 scripts/validate_protocol.py
python3 -m unittest discover -s tests -v
git diff --check
```

The validator checks action-grid arithmetic, field types, split allocations, update boundaries, and budget consistency. The tests exercise protocol validation, not model training or checkpoint restoration.

For a completed full-study registration, use `python3 scripts/validate_protocol.py PATH --require-frozen`. The checked-in design template **must fail this stricter check** while required values are unresolved. Passing it verifies structural completeness only; it does not inspect referenced artifacts, establish statistical power, certify restoration, or authorize spending. E0 and E2 execution still require their stage-specific records and gates in the protocols.

Use the connected Codex Cloud environment for repository work. GPU training infrastructure will be configured separately when the experiment runner and measured resource requirements exist.
