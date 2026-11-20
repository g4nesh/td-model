# TD Model

Research toward a reusable model that predicts how a training intervention will change a running model's eventual performance. The proposed model acts as a numerical critic for a coding agent or training controller: it scores candidate changes before spending compute on them.

**Status:** an executable experiment pipeline now ingests public logs, audits and groups runs, creates leakage-resistant splits, trains numerical and MLP baselines, saves predictors, and collects controlled checkpoint branches. Public-data regression and deterministic CPU branch smoke experiments have run. This does not establish transferable intervention prediction or training-compute savings.

## Research question

Can a model trained on previous training interventions rank proposed changes on unseen training conditions, allowing a controller to reach target quality with fewer real experiments than strong tuning and agent baselines?

The prediction target is improvement relative to continuing the existing recipe:

```text
benefit(state, action) = final_loss(state, continue) - final_loss(state, action)
```

Positive values mean the intervention helps. Inputs would include configuration, recent training history, optimizer-state summaries, remaining budget, and a proposed action. Outputs would include predicted benefit, uncertainty, and failure risk.

## Start here

- [Local handoff and GitHub synchronization](docs/local-handoff.md)
- [November 20 GPU execution and local restoration receipts](reports/gpu-2026-11-20/README.md)
- [Experiment runbook and commands](docs/experiment-runbook.md)
- [Checkpoint branching contract](docs/branching-protocol.md)
- [Confirmatory statistical analysis](docs/statistical-analysis.md)
- [Baselines and ablation protocols](docs/baselines-and-ablations.md)
- [Draft study template](protocols/study-template.json)
- [Bounded real-GPU proof-of-concept protocol and launch](docs/gpu-poc-runbook.md)
- [Collected corpus snapshot](catalog/collected_snapshot.json)
- [Executed experiment results](catalog/experiment_results.json)
- [Integrity test record](catalog/validation.json)
- [Public source catalog](catalog/sources.json)
- [November 19 feasibility review and model build plan](docs/research-update-2026-11-19.md)
- [First experiment and evaluation protocol](docs/experiment-plan.md)
- [Annotated research map — 41 works and datasets](docs/literature.md)
- [Original research map as JSON](exa-results/training-dynamics-2026-11-09/source-map.json)
- [Original research map as HTML](exa-results/training-dynamics-2026-11-09/source-map.html)

The original literature map's cutoff is November 9, 2026. The November 19 review adds newer evidence, including ICICLE, Meta Models and the revised Neural Neural Scaling Laws paper. The original source map records 303 search-result slots, including duplicates; this is not a count of unique papers read in full. Reported paper results have not been independently reproduced.

The active local corpus is `data/consortium-v2/records.jsonl`: 247,153 deduplicated metric trajectories and 17,784,969 curve points across 96 prediction tasks and 16 recipe families. The full-corpus configuration experiment evaluated all 96 tasks and saved 288 models. A separate NCPL ablation saved 30 models, including MLP ensembles; a synthetic intervention smoke saved 12. Counts include multiple metrics per source run. See the snapshots for exclusions, source counts and exact splits.

## Implemented experiment paths

`tdmodel ingest`, `assemble`, `audit`, and `split` produce provenance-preserving JSONL and experimental partitions. `train` fits per-task dummy, nearest-neighbor, ridge, boosted-tree and optional MLP ensemble predictors; `predict` loads their saved artifacts. Model selection and interval calibration use disjoint validation groups, with whole parent/configuration groups kept out of the final test partition.

`branch-smoke` and `collect` save complete local float32 training state and fork persistent learning-rate/weight-decay interventions. Exact unchanged-resume checks and sibling-isolation tests precede collection. `target_kind=benefit` trains a numerical critic from pre-action observations and matched control outcomes. Synthetic demonstration data are tagged and excluded by default.

The original 32-parent proposal is retained as a historical design; its 864 branches are not a completed scientific dataset. The staged protocol now proposes a 72-slot engineering pilot and separately gated confirmation. The authorized bounded GPU proof of concept is a separate exploratory study: 48 parents on version-pinned WikiText-2, two model sizes, and 144 or 288 LR intervention outcomes depending on measured runtime. On November 20, CUDA integrity checks, both runtime profiles, and the development signal gate passed on an RTX 4090. The complete 288-branch design is now collecting under its four-hour orchestration budget; see the execution receipts above. The implementation executes control continuations. Distributed training, AMP and universal cross-task predictors are outside the implemented scope.

## Prior art and claim boundaries

The broad idea is established. The [2019 training forecaster](https://openreview.net/pdf?id=ByxHJeBYDB) and [LODE](https://arxiv.org/html/2509.23052v1) model training dynamics for control; [MetaPB2](https://openreview.net/forum?id=d9htascfP8) transfers historical experiments into online adaptation; [NCPL](https://arxiv.org/html/2602.10300) predicts loss from training configurations; and [OPAL](https://arxiv.org/abs/2610.33826) modifies optimizer code during training.

A contribution here would require demonstrated transfer, better intervention decisions, or lower total cost against relevant reproduced baselines. Combining these components is not itself evidence of novelty or superiority.

## Development environment

Use Python 3.11+, a virtual environment, and the declared package extras. The runbook contains source-pinned collection, baseline and branch commands. The current cloud workspace has a CPU PyTorch installation. Raw corpora, trained models and checkpoints remain in ignored `data/` and `runs/`; Git tracks code, configurations and compact manifests.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[ingest,test]'
.venv/bin/python -m pytest
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
git diff --check
```

Install the optional training dependency for branch tests and collection. The November 20 study uses the user's existing GPU pod; no additional instance was rented. Read [IMPLEMENTATION_CONTRACT.md](IMPLEMENTATION_CONTRACT.md) for the normalized record contract.
