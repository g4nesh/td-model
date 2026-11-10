# TD Model

Research toward a reusable model that predicts how a training intervention will change a running model's eventual performance. The proposed model acts as a numerical critic for a coding agent or training controller: it scores candidate changes before spending compute on them.

**Status:** research and experiment design. No training pipeline, trained predictor, or experimental results have been implemented yet.

## Research question

Can a model trained on previous training interventions rank proposed changes on unseen training conditions, allowing a controller to reach target quality with fewer real experiments than strong tuning and agent baselines?

The prediction target is improvement relative to continuing the existing recipe:

```text
benefit(state, action) = final_loss(state, continue) - final_loss(state, action)
```

Positive values mean the intervention helps. Inputs would include configuration, recent training history, optimizer-state summaries, remaining budget, and a proposed action. Outputs would include predicted benefit, uncertainty, and failure risk.

## Start here

- [First experiment and evaluation protocol](docs/experiment-plan.md)
- [Annotated research map — 41 works and datasets](docs/literature.md)
- [Original research map as JSON](exa-results/training-dynamics-2026-11-09/source-map.json)
- [Original research map as HTML](exa-results/training-dynamics-2026-11-09/source-map.html)

The literature search cutoff is November 9, 2026. The source map records 303 search-result slots, including duplicates; this is not a count of unique papers read in full. Reported paper results have not been independently reproduced.

## First milestone

Build a checkpoint-forking evaluator. Save complete training state, fork controlled learning-rate and weight-decay interventions, continue to a common endpoint, and measure action regret on held-out training conditions. Start with inexpensive predictive baselines before a larger sequence model.

The proposed pilot has 32 independent parent runs, three checkpoint stages, and nine actions: 864 branch outcomes. These are design numbers, not a completed dataset or an approved GPU allocation. Hardware, datasets, model configurations, and runtime budgets still need to be specified and profiled.

## Prior art and claim boundaries

The broad idea is established. The [2019 training forecaster](https://openreview.net/pdf?id=ByxHJeBYDB) and [LODE](https://arxiv.org/html/2509.23052v1) model training dynamics for control; [MetaPB2](https://openreview.net/forum?id=d9htascfP8) transfers historical experiments into online adaptation; [NCPL](https://arxiv.org/html/2602.10300) predicts loss from training configurations; and [OPAL](https://arxiv.org/abs/2610.33826) modifies optimizer code during training.

A contribution here would require demonstrated transfer, better intervention decisions, or lower total cost against relevant reproduced baselines. Combining these components is not itself evidence of novelty or superiority.

## Development environment

The current repository contains documentation and research data. It has no third-party runtime dependencies. Python 3 can validate the machine-readable source map:

```sh
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
git diff --check
```

Use the connected Codex Cloud environment for repository work. GPU training infrastructure will be configured separately when the experiment runner and measured resource requirements exist.
