# Running the training dynamics experiments

For the current generalized-forecasting objective, start with the
[forecasting runbook](forecasting-runbook.md). The fixed-prefix, multi-horizon
F1 baseline runner, prefix-only future inference, registration linter and
corpus audits are implemented. The [November 22 results](../reports/forecasting-baselines-2026-11-22/README.md)
and [interpretation](../reports/forecasting-baselines-2026-11-22/interpretation.md)
cover 174 completed fits on 2,235 logging-dense retrospective trajectories,
excluding 18 profiling fits. The [formal forecasting plan](forecasting-experiment-plan.md)
still proposes three unimplemented mechanism studies and a separately gated
F3 confirmation. The commands below retain the earlier public endpoint and
intervention scope.

The implementation separates public observed-outcome prediction from controlled intervention prediction. Public logs do not provide counterfactual action labels. Synthetic branch demonstrations exercise the code and are excluded from public-data training by default.

## Installation

Run from the repository root with Python 3.11 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[ingest,test]'
.venv/bin/python -m pip install 'torch>=2.3,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest
```

The last installation is the CPU branch-runner dependency. For CUDA use the appropriate official PyTorch build. The runner supports one process in float32; AMP and distributed restoration are not implemented. NumPy/scikit-learn handle the public-log baselines. Installation and executed package versions are recorded in experiment manifests.

## Collect and organize public logs

Pinned source versions and artifact details are in `configs/public_sources.json`, `catalog/sources.json`, and `catalog/benchmark_sources.json`. The benchmark collection downloads approximately 579 MB of compressed/source artifacts and produces a larger normalized corpus. Have several GB of local disk and sufficient memory for compact feature tables. Curves are read as a stream rather than held all at once during assembly and baseline fitting.

```bash
.venv/bin/tdmodel ingest ncpl --revision b8d713873073cd3f6c5efb5a44b51e77b49bb19b --output data/ncpl
.venv/bin/tdmodel ingest delphi --revision 78f8e0c57d76326876e93d925354aad156188f08 --output data/delphi
.venv/bin/tdmodel ingest benchmarks --output data/sources/benchmarks
.venv/bin/tdmodel assemble data/ncpl/records.jsonl data/delphi/records.jsonl data/sources/benchmarks/records.jsonl --output data/consortium
.venv/bin/tdmodel split data/consortium/records.jsonl --output data/consortium/split.json
```

Outputs are immutable: rerunning into a completed directory fails rather than overwriting it. Reuse verified existing outputs or choose a fresh directory. The collected snapshot identifies the actual paths used in this workspace. Original downloads, source manifests and hashes remain in ignored `data/`; compact provenance summaries remain in `catalog/`.

The corpus has a combined `records.jsonl`, audit/manifest, duplicate aliases and `partitions/<experiment-type>/<recipe-family>.jsonl`. Every record retains the full recipe, model/task identifiers, metric, original source, outcome status and provenance. The split file records every run's assignment and its whole group. Exact duplicates and their sibling connections are resolved before partitioning.

Recipe-family directories are for discovery, not permission to pool incompatible targets. Training uses a task key combining source, model family, dataset/version/tokenizer, metric name/split/unit/direction and budget axis. NCPL training loss and validation loss remain separate. LCBench accuracy percentages remain distinct from other accuracy scales. Delphi endpoints do not become fabricated partial curves. Derived figure rows are excluded, and failed/empty measured records remain in the corpus for auditing.

Run counts, metric records, curve points and unique groups describe different things. PD1 and LCBench each emit two validation metrics per raw training run. A group may combine replicated configurations and shared-prefix runs; it is a conservative split unit, not proof of statistical independence.

## Train the numerical models

```bash
.venv/bin/tdmodel train data/consortium/records.jsonl --split data/consortium/split.json --config configs/baseline_corpus.json --output runs/public-config-baselines
```

This runs fixed configuration-only dummy, ridge and boosted-tree baselines per compatible task. Endpoint-only Delphi measurements participate. `configs/baseline_quick.json` adds nearest-neighbor retrieval and config/prefix/combined ablations; `configs/baseline_mlp.json` adds a neural-network ensemble. Those prefix comparisons use a common cohort with a usable observed prefix, so endpoint-only records are excluded and counted. Use configuration-only runs to include them.

All features are extracted before the requested horizon. Source/run/group IDs and outcome-like fields are excluded. Preprocessing is fitted on training data only. Validation groups are divided into model-selection and interval-calibration subsets; the final test groups are separate. Reports include MAE/RMSE, grouped uncertainty, comparable-horizon ranking, interval coverage, exclusions, configuration, hashes, versions and measured CPU time. Intervals may be unavailable with too few calibration groups and are not guaranteed under distribution shift.

Unknown-completion records are explicitly evaluated at their observed endpoints with that horizon supplied as a query. This is not a forecast of an unknown future termination time. Failed/censored targets are retained in the corpus but excluded from successful-outcome regression. No calibrated failure classifier is claimed.

Artifacts include `report.json`, settings, task-specific `*.joblib` models and held-out predictions. Only load locally trusted joblib files. Select a model using `selected_by_validation_mae`, not by choosing the best reported test result after inspecting it.

```bash
.venv/bin/tdmodel predict runs/EXPERIMENT/TASK/combined__hist.joblib data/queries.jsonl --target-step 10000 --output runs/predictions.json
```

Queries retain schema/task identity but may have only observed curve points and null outcomes. Supply `--target-step` or a positive `budget.planned`. The model rejects a different task identity rather than silently treating incompatible tasks as transferable.

## Evaluate transfer separately

```bash
.venv/bin/tdmodel split data/consortium/records.jsonl --holdout-field model.parameter_count --minimum-test-value 500000000 --output data/consortium/split-large-models.json
.venv/bin/tdmodel split data/consortium/records.jsonl --holdout-field recipe_family --holdout-values muon soap --output data/consortium/split-optimizers.json
```

Use a fresh training output for each split and freeze choices before reading final tests. The schema also permits source, data-domain and architecture holdouts. Current task-specific baselines will skip entirely unseen task identities because they have no training data for that task; they do not yet establish cross-domain or cross-architecture transfer. Implementing a transferable representation remains a subsequent model experiment.

## Generate controlled interventions

```bash
.venv/bin/tdmodel branch-smoke --output runs/branch-smoke-new
.venv/bin/tdmodel collect --config configs/branch_smoke_matrix.json --output runs/branch-matrix-new --preflight
.venv/bin/tdmodel collect --config configs/branch_smoke_matrix.json --output runs/branch-matrix-new
```

The matrix is deliberately small and synthetic. It verifies a complete collection-to-benefit-training path without claiming language-model quality. The collector checks unchanged resume and sibling independence, then executes persistent LR/WD multipliers from saved checkpoints. It preserves model, optimizer, scheduler, RNG, sampler state and the pre-action telemetry prefix. Every real parent receives its own unchanged-resume check. Checkpoint SHA256 and implementation/config hashes are recorded.

For a real workload, copy `configs/branch_text_template.json` and set explicit, distinct, previously partitioned train/validation/test text files, data name and license. The byte tokenizer keeps the implementation self-contained. Configure architecture, total steps, seeds, branch stages and actions; `parents` overrides allow size/domain/recipe sweeps. Test data are reserved and are not used to rank actions. Partition distinct files by source/document before collection; merely using different filenames cannot establish absence of content overlap.

Preflight reports optimizer steps and workload equivalents, not dollar costs. The implementation executes control branches. The 32-parent, three-stage, nine-action pilot therefore represents 464 parent-run equivalents, assuming equal per-step cost. The earlier 416 estimate required control reuse, which this runner does not implement. Profile first; collection runs only on explicitly selected local hardware.

## Train the intervention benefit model

```bash
.venv/bin/tdmodel assemble runs/branch-matrix-new/records.jsonl --output data/branch-matrix-new
.venv/bin/tdmodel split data/branch-matrix-new/records.jsonl --output data/branch-matrix-new/split.json
.venv/bin/tdmodel train data/branch-matrix-new/records.jsonl --split data/branch-matrix-new/split.json --config configs/baseline_intervention_smoke.json --output runs/benefit-smoke-new
```

Benefit is unchanged final loss minus intervention final loss, maximized within the same checkpoint and horizon. Features use only the saved pre-action prefix plus candidate action and known horizon. Neither future branch observations nor the realized unchanged outcome enters features. The synthetic opt-in in this configuration is for the engineering smoke only; disable it for scientific claims on measured real-text runs. Tiny-group intervals can be unsupported and should remain so.

The current ranking evaluation compares successful branches; it does not establish a reliable policy for avoiding failures. More real, varied parents and failure examples are necessary before claiming transferable intervention forecasts or agent compute savings.

## Integrity checks and remaining scope

Tests cover corrupt curves, source units, source endpoints, duplicate/parent alias connections, whole-group splits, frozen preprocessing, prefix leakage, independent calibration groups, benefit direction and full checkpoint restoration. Run the complete test suite and `git diff --check` after changes. No test suite proves an absence of mistakes; retain manifests and inspect surprising results before expanding compute.

The implemented experiment system supports data collection, organization, baseline fitting, saved prediction and local controlled branches. A universal backbone, distributed collection, rich optimizer/weight encoders, data-mixture interventions and multi-agent closed-loop effectiveness studies remain separate research work. Public checkpoint sources and synthetic priors are cataloged for expansion; cataloging them does not count them as downloaded training logs.

## Completed workspace experiments

The authoritative active corpus is `data/consortium-v2/records.jsonl`, built from NCPL, Delphi and `data/sources/benchmarks-v2/records.jsonl`. Earlier unversioned benchmark/consortium outputs are superseded. The [collected snapshot](../catalog/collected_snapshot.json) records exact file hashes and counts; [executed results](../catalog/experiment_results.json) preserve per-task metrics without averaging incompatible scales.

| Experiment | Executed scope | Local report |
| --- | --- | --- |
| Full measured corpus, configuration features | 96 tasks, 288 fitted dummy/ridge/tree models; 14,534 failed metric records excluded from regression and retained in the corpus | `runs/public-config-baselines/report.json` |
| NCPL config/prefix/combined comparison | Two tasks, 30 fitted models including MLP ensembles; 202 records lacked the requested prefix and were excluded | `runs/ncpl-baselines/report.json` |
| Synthetic matched-benefit integration | 36 branch records, 12 fitted models; uncertainty unsupported with too few calibration groups | `runs/baseline-intervention-validation/experiment/report.json` |
| Saved-model inference | CLI predictions matched held-out replay after future observations were removed | `runs/inference-smoke/prediction.json` |
| WikiText-2 GPU POC, November 20 | 48 parents, 288 successful branches, fixed recipe/scale holdouts; selected tree matched constant 2x LR, with no incremental benefit | [GPU execution report](../reports/gpu-2026-11-20/README.md) |

The combined corpus contains 247,153 metric trajectories and 17,784,969 points after removing 470 exact normalized duplicates. Group assignments yield 173,041 training, 37,040 validation and 37,072 test records. These include multiple metrics per source run, empty failed curves and endpoint-only observations; consult the eligibility counts for each experiment. No actual training-compute savings are inferred from these offline predictions.

The historical [validation record](../catalog/validation.json) records 107 passing tests, one CUDA-only test skipped locally, and exact implementation hashes. The historical [tested environment](../catalog/environment-tested.json) records package versions for those CPU experiments. The [GPU preparation record](../catalog/gpu_poc_preparation.json) predates execution. The [November 20 GPU report](../reports/gpu-2026-11-20/README.md) supersedes the earlier access-blocked status: it records the RTX 4090 environment, 132 passing tests including CUDA restoration, profiling, and the bounded real-text study's execution status. The authenticated Jupyter route works despite the Mac SSH key being rejected.
