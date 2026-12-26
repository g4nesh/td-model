# Reproducing the December 26 pilots

The base [November corpus](https://github.com/g4nesh/td-model/releases/tag/forecasting-baselines-2026-11-22)
is unchanged. The [supplement](https://github.com/g4nesh/td-model/releases/tag/forecasting-pilot-2026-12-26)
contains the five new run and diagnostic directories. Their 123 files include
all coefficients, models, raw predictions, labels and receipts. The normal
[handoff](../../docs/local-handoff.md) restores both releases. On a machine
with the base restored and dependencies installed, add only the supplement
with the following command from the repository root.

```sh
.venv/bin/python scripts/experiment_archive.py restore --tag forecasting-pilot-2026-12-26
```

The [file manifest](../../catalog/artifact_snapshots/forecasting-pilot-2026-12-26.files.json)
records SHA256 and bytes for each output. The scoped snapshot was packed by
`scripts/experiment_archive.py` from copies of the five new directories under
their original relative paths. The [publication receipt](../../catalog/artifact_snapshots/forecasting-pilot-2026-12-26.published.json)
verifies all nine assets. The [download check](../../catalog/artifact_snapshots/forecasting-pilot-2026-12-26.verified.json)
covers all seven downloaded parts and every uncompressed file against the
local originals. The combined cached restore verified 2,138 base files and 123
supplemental files without replacing any local file.

## Rebuild the analysis

Use a fresh output directory for each run. The following commands use the
existing project virtual environment. Keep the paired output and diagnostics
names distinct. The score script expects the diagnostics directory name to
include `-diagnostics` immediately before the final run suffix.

```sh
.venv/bin/python scripts/paired_forecast.py --output runs/paired-forecast-new
.venv/bin/python scripts/audit_marin_poc.py --output reports/marin-audit-new.json
.venv/bin/python -m tdmodel forecast data/consortium-v2/records.jsonl --config configs/forecasting_progress_pilot.json --output runs/forecasting-progress-new
.venv/bin/python scripts/forecasting_diagnostics.py runs/forecasting-progress-new --output runs/forecasting-progress-diagnostics-new
.venv/bin/python -m tdmodel forecast data/consortium-v2/records.jsonl --config configs/forecasting_progress_size.json --output runs/forecasting-size-new
.venv/bin/python scripts/forecasting_diagnostics.py runs/forecasting-size-new --output runs/forecasting-size-diagnostics-new
.venv/bin/python scripts/score_progress_pilot.py --grouped runs/forecasting-progress-new --size runs/forecasting-size-new --output reports/progress-new.json
python3 scripts/render_forecast_replay.py --run runs/forecasting-progress-new --size-run runs/forecasting-size-new --output reports/replay-new.html
```

The saved run suffix is `20261226`. The original [paired design](design.md)
is commit `9df882e`, the paired replay and old Marin audit are `6d83480`,
the relative-time run is `866110d`, and the size holdout is `338b40a`.
The archived WikiText records have SHA256
`42266126d231ef4e0ccdd759ef8c4df7ae3b607d42e209ddfd9d4d06edbf39ab`.
The Marin source is the November consortium corpus with SHA256
`12597445b439c27de1df7e661dbadf0a56e325825b913bee926b2f5e5b4cff4e`.
The old receipt audit is pinned to the earlier adapter/schema hashes. A new
run has new timestamps, source hashes and timing metadata.

## Accounting and verification

The replays used the local Apple silicon CPU with Python 3.12.13 and NumPy
2.5.5. The run manifests record the platform and package versions. No new
language models were trained. Prior GPU collection cost is separate.

| Work | Wall seconds | Scope |
| --- | ---: | --- |
| Old Marin receipt audit | 7.236 | Command elapsed including source reconstruction and hashing |
| WikiText replay | 0.054 | 16 folds, 128 deterministic ridge fits and fixed controls, 0.040 process CPU seconds |
| Marin grouped split | 14.235 | 12 completed fits, 9.759 fit/receipt CPU seconds |
| Marin size holdout | 15.164 | 12 completed fits, 11.812 fit/receipt CPU seconds |
| Grouped and size diagnostics | 9.341 and 8.662 | Independent checks of both stored runs |

Timings exclude packaging and reporting. The paired replay time covers input
checks through scoring and excludes final summary and checksum writes. The
paired check verified 50 source bindings, reconstructed all fold outputs from
saved coefficients, and checked the training equations. The two Marin audits
covered 96 indexed files, 24 model contexts and 12,352 prediction receipts.
All 16 partition scores were independently reproduced within 4.5e-16.
The supplementary [score tables](progress.json) use actual timestamps and
preserve the development-selected method even where another method wins on
the evaluation set. The horizon subgroups can share related-run clusters.

Both protocol validators and both source JSON checks passed. Local pytest
reported 221 passes, 46 subtests and 10 training-related skips. Unittest
reported 63 passes. The nearest-neighbor library warned about physical CPU
core detection and fell back to logical cores. No new CUDA test was run.
Headless Chrome checked both evaluations, navigation, model changes, reveal
and reset behavior, offline requests and phone/desktop layout at 390 and
1,150 pixels. The viewer rounds curve values to six decimal places for
display. Aggregate scores use the unrounded prediction files.
