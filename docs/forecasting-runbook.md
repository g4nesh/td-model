# Running fixed-prefix forecasting experiments

The implemented F1 runner forecasts all requested future points from one fixed observation window. It fits source-specific baselines across historical runs; it does not update the observation window at each query. The [November 22 results](../reports/forecasting-baselines-2026-11-22/README.md) and [interpretation](../reports/forecasting-baselines-2026-11-22/interpretation.md) report the completed retrospective screen and its limitations.

The [formal experiment plan](forecasting-experiment-plan.md) separately proposes M1 progress coordinates, M2 richer state and M3 cross-scale residual transport. None of those three mechanisms has been implemented or measured in this baseline screen. In particular, the prefix power-curve residual baseline below is not M3 cross-scale transport. The [registration template](../protocols/forecasting-study-template.json) remains a draft for F3 confirmation: its unresolved scientific and resource bindings intentionally fail `--require-frozen`. F1 development can operate under its own bounded configuration without claiming F3 readiness.

## What the completed screen measures

The input is `data/consortium-v2/records.jsonl`. The runner keeps NCPL Marin C4 validation loss and NCPL StepLaw smoothed training loss in separate cohorts. Both use nats/token and recorded steps, but they measure different targets and must not be averaged into one accuracy score. Completion status is unknown. The target horizon is supplied from each recorded curve's last timestamp, and the endpoint is that curve's last measured value, not a certified planned completion or necessarily `outcome.value`.

Every panel uses the same logging-dense population: 1,066 of 2,507 Marin records and 1,169 of 2,581 StepLaw records have at least two observations by 5% of their observed horizon. All 2,235 eligible records are used; the full screen has no per-cohort cap. This eligibility condition applies even to the zero-prefix panel. Counts refer to metric trajectories and conservative related-run groups, not verified independent recipe families.

For an observation fraction `p` and supplied horizon `H`, the cutoff is `floor(p * H)`. Every future query sees only observations at or before that cutoff. At `p = 0`, even initialization is hidden. The screen uses observation fractions 0%, 5%, 10%, 25% and 50%, with requested future fractions 10%, 25%, 50%, 75% and 100% that remain beyond the cutoff. Retrospective scoring uses the first logged point at or after each requested fraction and always includes the observed endpoint; it does not interpolate future losses. Exact query timestamps and prefix hashes are recorded.

Connected groups combine source grouping, matching configurations and exact first-five-point signatures. Outcome-blind hash assignment allocates 60% of groups to training, 20% to development and the remainder to the partition named `test`. These partitions are stable across prefix budgets. All current results, including `test`, are exposed development evidence. Conservative grouping reduces known dependence; it does not certify independent families or prospective sealing.

Models share the same training query rows within a panel. Preprocessing is fitted on training groups only. Endpoint scoring averages runs within each group and then weights groups equally; suffix scoring also averages queries within a run. Model selection uses development endpoint MAE, then inference-and-receipt time, then model name. Tree and MLP models use seeds 17, 29 and 43, averaged as an ensemble. A failed seed or invalid output invalidates the model panel rather than dropping a hard case. The paired cluster-bootstrap intervals are descriptive and conditional on the fitted ensembles; no prediction intervals are calibrated.

Increasing the prefix changes the remaining training query grid and can change the selected architecture. Therefore cross-prefix curves compare pipelines; they do not isolate the effect of extra observations. Matched tree and MLP controls within a panel provide the more direct history comparison.

## December 26 follow-up

The [forecast pilot](../reports/forecasting-pilot-2026-12-26/README.md) adds
two optional ExtraTrees variants. `progress_config` uses the recipe and
known query timing, including the ratio of query step to supplied horizon.
`progress_prefix` also uses the existing fixed early observations. The
original configurations still use their original feature sets.

The optional `largest_parameter_count` split holds out every eligible run at
the largest size, reserves `development_share_of_smaller` of remaining groups
for development by seeded hash and trains on the rest. It requires a full
uncapped cohort with known sizes and refuses mixed-size lineage groups.
See the [reproduction commands](../reports/forecasting-pilot-2026-12-26/reproduce.md).

## Configurations and commands

Use the existing Python 3.11+ project environment with the dependencies in [the main runbook](experiment-runbook.md). These commands fit CPU forecasting models and use a cooperative wall-time cap checked before each fit. One native fit may overrun the cap. They do not launch a base-model training job. Choose a fresh output directory for each invocation.

| Configuration | Role | Recorded output |
| --- | --- | --- |
| `configs/forecasting_profile.json` | Bounded 5% wiring/profile screen: one seed, capped whole-group subset | `runs/forecasting-profile-20261122`: 18 fits, separate from results |
| `configs/forecasting_baselines.json` | Original v1 screen: nine baseline types | `runs/forecasting-baselines-20261122`: 144 fits |
| `configs/forecasting_config_mlp.json` | Configuration-only MLP control added after inspecting v1 | `runs/forecasting-config-mlp-20261122`: 30 fits |
| `configs/forecasting_baselines_v2.json` | All ten baseline types in one fresh run | Ready configuration; no separate completed v2 run is claimed |

The ten baselines are a training mean, last observation, per-run linear-log curve, constrained power curve, nearest-neighbor retrieval, configuration-only ExtraTrees, configuration-plus-prefix ExtraTrees, power-curve residual ExtraTrees, configuration-only MLP and configuration-plus-prefix MLP. At zero prefix, only the training mean and configuration models are fitted. Trees and MLPs have matched configuration/prefix variants; direct and residual trees receive the same prefix-derived curve feature. The controls are ordinary baselines, not novel-method claims.

A new complete baseline screen uses v2:

```sh
.venv/bin/python -m tdmodel forecast data/consortium-v2/records.jsonl \
  --config configs/forecasting_baselines_v2.json \
  --output runs/forecasting-baselines-v2-new
```

To reproduce the structure of the recorded v1 screen and its development revision in fresh directories:

```sh
.venv/bin/python -m tdmodel forecast data/consortium-v2/records.jsonl \
  --config configs/forecasting_baselines.json \
  --output runs/forecasting-baselines-v1-new
.venv/bin/python -m tdmodel forecast data/consortium-v2/records.jsonl \
  --config configs/forecasting_config_mlp.json \
  --output runs/forecasting-config-mlp-new
```

Those new runs use the current code and receive new manifests; the original recorded hashes and reports remain the evidence for the November 22 measurements. The scored v1 and supplement contain 174 fits, excluding the profile's 18 fits. The supplement repairs a missing matched-architecture control after results were inspected, so it is explicitly a development revision.

## Forecast future steps from a prefix-only record

Future inference does not require a completed curve, future timestamps or future labels. Supply normalized JSONL records with `run_id`, `group_id`, `source`, `metric`, `recipe`, `model`, `budget.axis = "steps"`, and the available `curve` points. An unknown/null outcome is permitted and ignored. Positive-prefix requests need at least one visible observation; zero-prefix requests hide all observations. The current artifacts accept only their fitted source cohort and its exact metric definition. Use the matching prefix model and compatible configuration schema; these artifacts do not verify generalization to arbitrary new model families or observation policies.

The caller supplies both the planned horizon and the exact future query steps. For example, the following requests predictions at steps 1,000, 5,000 and 10,000 from observations no later than step 500. The numbers are illustrative query settings, not a new measured experiment. The input may contain only the visible prefix.

```sh
.venv/bin/python -m tdmodel.forecasting_predict \
  --model runs/forecasting-baselines-20261122/ncpl-marin/prefix-0.05/extratrees_prefix-17.joblib \
  --model runs/forecasting-baselines-20261122/ncpl-marin/prefix-0.05/extratrees_prefix-29.joblib \
  --model runs/forecasting-baselines-20261122/ncpl-marin/prefix-0.05/extratrees_prefix-43.joblib \
  --records data/forecast-prefix.jsonl \
  --prefix-fraction 0.05 --horizon 10000 \
  --query-steps 1000 5000 10000 \
  --output runs/future-forecast-new.json
```

Use only trusted local joblib artifacts. Repeat `--model` to average the saved seed members; a failed member fails the whole request. The output contains model hashes, prefix hashes, declared horizon, cutoff, exact query steps, predictions and member predictions. It contains no future truth. Member spread is diagnostic, not calibrated uncertainty. The output file cannot be overwritten. A supplied future horizon permits a real forecast request but does not turn the retrospective training evidence into validated planned-completion accuracy.

## Artifacts, audits and reporting

Each experiment directory contains `config.json`, `manifest.json`, a complete `summary.json` attempt ledger and `artifact-manifest.json`. The manifest binds corpus and source-code hashes, package/platform versions, grouping and assignments. Each cohort/prefix directory contains seed models, separate truth files, per-seed and ensemble prediction receipts. Preserve unsuccessful attempts as well as completed predictions. Keep binary models and full artifacts in the project's immutable private snapshots; compact reports belong in `reports/`.

The diagnostics script checks manifest/artifact bindings, fixed-prefix receipts, group boundaries, saved model context and independently reconstructed scores. It loads trusted saved models; structural hashes and reproduced scores do not prove unrecorded ancestry is absent. Its code audit accepts a matching current file or the recorded Git revision and reports working-tree differences. To audit the recorded runs into new directories:

```sh
.venv/bin/python scripts/forecasting_diagnostics.py \
  runs/forecasting-baselines-20261122 \
  --output runs/forecasting-diagnostics-new
.venv/bin/python scripts/forecasting_diagnostics.py \
  runs/forecasting-config-mlp-20261122 \
  --output runs/forecasting-config-mlp-diagnostics-new
```

The combined report script takes the original run and non-overlapping supplement as two positional arguments. It verifies the common corpus/cohort contract, retains both source manifests, and recomputes development selection and matched-control comparisons. This command reproduces the results table and plots into a fresh report directory; the separately authored [interpretation](../reports/forecasting-baselines-2026-11-22/interpretation.md) is not generated by it.

```sh
.venv/bin/python scripts/report_forecasting.py \
  runs/forecasting-baselines-20261122 \
  runs/forecasting-config-mlp-20261122 \
  --output reports/forecasting-baselines-reproduced
```

The script currently expects this two-batch layout. Do not pass a v2 directory twice or merge overlapping model panels; a v2 run already contains the configuration-only MLP. Its own `summary.json` provides its complete scores and selections.

Read-only audits support planning the next mechanism experiment:

```sh
.venv/bin/python scripts/audit_forecasting_readiness.py \
  --output runs/forecasting-readiness-new.json
.venv/bin/python scripts/forecasting_mechanism_audit.py \
  --output runs/forecasting-mechanism-audit-new
.venv/bin/python scripts/forecasting_ladder_audit.py \
  --baseline-manifest runs/forecasting-baselines-20261122/manifest.json \
  --output runs/forecasting-ladder-audit-new
.venv/bin/python scripts/validate_forecasting_protocol.py
```

The ladder audit checks the actual eligible cohort and recorded grouping against the baseline manifest. Its matched scale ladders are metadata candidates, not verified paired training runs or completed M3 experiments. The readiness and mechanism audits likewise measure available evidence, not model performance. Follow the [interpretation and next experiments](../reports/forecasting-baselines-2026-11-22/interpretation.md) before defining new splits, acquiring anchors or collecting richer training state.
