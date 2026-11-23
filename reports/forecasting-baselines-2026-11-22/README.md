# Fixed-prefix forecasting baseline results

Measured November 22, 2026. Exposed retrospective development evidence; the three proposed mechanisms have not been compared head to head.

## Primary 5% screen

Endpoint MAE in source-native nats/token, equal weight per conservative lineage group. Marin is C4 validation loss; StepLaw is smoothed training loss. Do not average the two columns.

| Model | Marin development | Marin held-out | StepLaw development | StepLaw held-out |
| --- | ---: | ---: | ---: | ---: |
| extratrees_config | 0.011895 | 0.012977 | 0.046663 | 0.043497 |
| extratrees_prefix | 0.011075 | 0.011463 | 0.043542 | 0.041598 |
| last_value | 0.878378 | 0.898371 | 0.658004 | 0.689247 |
| log_curve | 2.599506 | 2.606977 | 0.833143 | 0.841169 |
| mlp_config | 0.015226 | 0.021986 | 0.030469 | 0.031400 |
| mlp_prefix | 0.018525 | 0.019685 | 0.029834 | 0.027522 |
| nearest | 0.028666 | 0.029309 | 0.094010 | 0.080938 |
| power_curve | 1.905119 | 1.815801 | 0.536369 | 0.579816 |
| residual_extratrees | 0.028462 | 0.024778 | 0.055267 | 0.060327 |
| train_mean | 0.247188 | 0.251390 | 0.276292 | 0.279104 |

Selection uses development endpoint MAE; held-out scores do not choose the method. Three fixed seeds are averaged for trees and MLPs; seeds do not add evaluation families.

## Prefix panels

| Source | Prefix | Development-selected model | Held-out endpoint MAE | Held-out suffix MAE | Held-out runs / groups |
| --- | ---: | --- | ---: | ---: | ---: |
| ncpl-marin | 0% | extratrees_config | 0.012817 | 0.028921 | 194 / 121 |
| ncpl-marin | 5% | extratrees_prefix | 0.011463 | 0.028819 | 194 / 121 |
| ncpl-marin | 10% | extratrees_prefix | 0.011371 | 0.021955 | 194 / 121 |
| ncpl-marin | 25% | extratrees_prefix | 0.009635 | 0.013347 | 194 / 121 |
| ncpl-marin | 50% | extratrees_prefix | 0.009090 | 0.008220 | 194 / 121 |
| ncpl-steplaw | 0% | mlp_config | 0.030633 | 0.045584 | 251 / 152 |
| ncpl-steplaw | 5% | mlp_prefix | 0.027522 | 0.044908 | 251 / 152 |
| ncpl-steplaw | 10% | mlp_prefix | 0.030562 | 0.043935 | 251 / 152 |
| ncpl-steplaw | 25% | mlp_config | 0.024866 | 0.034897 | 251 / 152 |
| ncpl-steplaw | 50% | mlp_prefix | 0.013390 | 0.012567 | 251 / 152 |

Every panel uses the same records with at least two observations by 5%: Marin 1,066/2,507, StepLaw 1,169/2,581. This includes initialization where logged. Configuration-only and later-prefix panels therefore describe this logging-dense subset. Suffix training/query support changes with cutoff; cross-prefix trends are pipeline comparisons. Within-panel matched tree/MLP ablations isolate added prefix inputs more directly.

![Fixed-prefix baseline comparison](overview.png)

## Integrity and scope

- One immutable visible prefix serves every future query. Later query times cannot reveal additional history. Held-out inference receives an empty future-truth field.
- Query timestamps use the first logged point at or after each requested fraction. No future-value interpolation. The last curve value is the endpoint, which may differ from the source's reported final value.
- Connected split groups join source groups, matching configurations and exact first-five-point signatures. Marin has 87 cross-group signatures; 90 additional joins reduce 1,372 groups to 1,282 before eligibility. This is conservative dependence handling, not certified independent family sampling.
- Splits are 60% training, 20% development, and the remaining groups held out. The original screen used 144 fits; the missing configuration-only MLP control adds 30 fits. No external pretrained forecasting model, prospective confirmation, calibrated intervals or compute-savings test was run.
- All fitted transforms use training groups. Invalid outputs or a missing seed invalidate the corresponding model panel; they cannot disappear from a complete-case score.
- These scored forecasting experiments ran on the Mac CPU. The initially rejected SSH connection was subsequently repaired with explicit approval. GPU environment and restoration checks are separate readiness work, documented in validation.json; they are not forecasting measurements.

Full predictions, fitted models, group assignments, per-seed attempts and hashes are preserved in the artifact snapshot. Compact metrics are in `results.json`; the interpretation and next experiments are in `interpretation.md`.

## Preservation and runtime validation

The [complete private snapshot](https://github.com/g4nesh/td-model/releases/tag/forecasting-baselines-2026-11-22)
preserves all historical and new artifacts: 2,138 files, including every fitted
model, forecast, diagnostic attempt and generated GPU test fixture. All 262
uploaded assets passed server SHA256 checks, and the complete cached archive
passed restoration against the Mac. The [publication receipt](../../catalog/artifact_snapshots/forecasting-baselines-2026-11-22.published.json)
and [verification receipt](../../catalog/artifact_snapshots/forecasting-baselines-2026-11-22.verified.json)
distinguish full local restoration from cold-download spot checks.

[Validation](validation.json) records 205 Mac tests with 10 Torch-related skips,
215 passing tests on the 4090 pod including exact CUDA restoration, 63 local
unittests, prediction audits and real prefix-only inference replays. SSH was
repaired with explicit approval and independently verified from the Mac.
